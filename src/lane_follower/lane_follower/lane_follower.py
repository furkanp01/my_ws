#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32
import cv2
import numpy as np
from cv_bridge import CvBridge

class RobustLaneDetector(Node):
    def __init__(self):
        super().__init__('robust_lane_detector')
        self.bridge = CvBridge()
        
        # ROS 2 Publishers
        self.offset_pub = self.create_publisher(Float32, '/lane_offset', 10)
        self.steering_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.debug_image_pub = self.create_publisher(Image, '/lane_detection_debug', 1)
        
        # ROS 2 Subscriber
        self.subscription = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.image_callback,
            10)
            
        # Parameters (tunable)
        self.declare_parameter('kp', 0.5)
        self.declare_parameter('ki', 0.1)
        self.declare_parameter('kd', 0.2)
        self.declare_parameter('forward_speed', 0.5)
        self.declare_parameter('canny_low', 50)
        self.declare_parameter('canny_high', 150)
        self.declare_parameter('hough_threshold', 50)
        self.declare_parameter('min_line_length', 40) # Changed to be consistent with previous example
        self.declare_parameter('max_line_gap', 30) # Changed to be consistent with previous example
        self.declare_parameter('min_line_angle', 20.0) # Added missing parameter
        self.declare_parameter('smoothing_factor', 0.2)
        
        # State variables
        self.last_known_lane_width = None
        self.last_known_offset = 0.0
        self.prev_error = 0
        self.integral = 0
        
        self.get_logger().info("Robust Lane Detector Node initialized")

    def region_of_interest(self, img, vertices):
        mask = np.zeros_like(img)
        cv2.fillPoly(mask, vertices, 255)
        masked = cv2.bitwise_and(img, mask)
        return masked

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            height, width = cv_image.shape[:2]
            
            # Get parameters
            canny_low = self.get_parameter('canny_low').value
            canny_high = self.get_parameter('canny_high').value
            hough_threshold = self.get_parameter('hough_threshold').value
            min_line_length = self.get_parameter('min_line_length').value
            max_line_gap = self.get_parameter('max_line_gap').value
            min_angle = self.get_parameter('min_line_angle').value
            smoothing_factor = self.get_parameter('smoothing_factor').value
            
            # Image Processing
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, canny_low, canny_high)
            
            # ROI
            roi_vertices = np.array([
                [(0, height), (width//2 - 50, int(height*0.6)), (width//2 + 50, int(height*0.6)), (width, height)]
            ], dtype=np.int32)
            
            # `roi` değişkeni burada tanımlanıyor
            roi = self.region_of_interest(cv_image, roi_vertices) 
            masked_edges = self.region_of_interest(edges, roi_vertices)

            # Detect lines
            lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, hough_threshold, 
                                  minLineLength=min_line_length, maxLineGap=max_line_gap)

            left_lines, right_lines = [], []
            line_img = roi.copy()

            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    angle = np.degrees(np.arctan2(y2-y1, x2-x1))
                    min_angle = self.get_parameter('min_line_angle').value
                    
                    if abs(angle) > min_angle:
                        # Calculate line properties
                        slope = (y2-y1)/(x2-x1) if (x2-x1) != 0 else 1000
                        intercept = y1 - slope*x1
                        line_length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                        
                        # Classify left/right lines
                        if slope < 0 and x1 < width/2 and x2 < width/2:
                            left_lines.append((slope, intercept, line_length))
                        elif slope > 0 and x1 > width/2 and x2 > width/2:
                            right_lines.append((slope, intercept, line_length))
                            
                        cv2.line(line_img, (x1,y1), (x2,y2), (255,0,255), 2)
            
            # Calculate lane center and offset
            image_center = roi.shape[1] / 2
            center_offset = self.last_known_offset  # Varsayılan olarak son bilinen ofseti kullan
            center_x = None # center_x'i başlangıçta tanımla

            if left_lines and right_lines:
                left_avg_slope = np.average([l[0] for l in left_lines], weights=[l[2] for l in left_lines])
                left_avg_intercept = np.average([l[1] for l in left_lines], weights=[l[2] for l in left_lines])
                right_avg_slope = np.average([r[0] for r in right_lines], weights=[r[2] for r in right_lines])
                right_avg_intercept = np.average([r[1] for r in right_lines], weights=[r[2] for r in right_lines])

                y = roi.shape[0]
                left_x = int((y - left_avg_intercept) / left_avg_slope) if left_avg_slope != 0 else 0
                right_x = int((y - right_avg_intercept) / right_avg_slope) if right_avg_slope != 0 else roi.shape[1]

                lane_center = (left_x + right_x) / 2
                center_offset = (image_center - lane_center) / (roi.shape[1] / 2)
                
                self.last_known_lane_width = abs(right_x - left_x)
                center_x = lane_center

                cv2.line(line_img, (left_x, y), (left_x, y-50), (0,255,0), 3)
                cv2.line(line_img, (right_x, y), (right_x, y-50), (0,255,0), 3)

            elif left_lines or right_lines:
                # Only one line detected - use historical lane width
                if self.last_known_lane_width is not None:
                    if left_lines:
                        left_avg = np.average([l[0] for l in left_lines], weights=[l[2] for l in left_lines])
                        left_int = np.average([l[1] for l in left_lines], weights=[l[2] for l in left_lines])
                        left_x = int((roi.shape[0] - left_int) / left_avg)
                        lane_center = left_x + self.last_known_lane_width/2
                    else:
                        right_avg = np.average([r[0] for r in right_lines], weights=[r[2] for r in right_lines])
                        right_int = np.average([r[1] for r in right_lines], weights=[r[2] for r in right_lines])
                        right_x = int((roi.shape[0] - right_int) / right_avg)
                        lane_center = right_x - self.last_known_lane_width/2
                    
                    center_offset = (image_center - lane_center) / (roi.shape[1] / 2)
                    center_x = lane_center
            
            # Apply low-pass filter to offset
            self.last_known_offset = 0.8*self.last_known_offset + 0.2*center_offset

            # Publish smoothed offset

            self.offset_pub.publish(Float32(data=self.last_known_offset))
            # Calculate and publish steering command
            steering_angle = self.calculate_steering_angle(self.last_known_offset, width)
            self.publish_steering_command(steering_angle)
            
            # Create and publish debug image
            # `debug_image` için `cv_image` yerine `line_img` kullanılıyor
            final_debug_image = self.create_debug_image(cv_image, left_lines, right_lines, center_x, self.last_known_offset)
            debug_msg = self.bridge.cv2_to_imgmsg(final_debug_image, "bgr8")
            self.debug_image_pub.publish(debug_msg)
            
            self.get_logger().info(f"Center offset: {self.last_known_offset:.1f}px, Steering angle: {steering_angle:.3f}")
            
        except Exception as e:
            self.get_logger().error(f"Error in image callback: {str(e)}")

    def calculate_steering_angle(self, center_offset, image_width):
        kp = self.get_parameter('kp').value
        ki = self.get_parameter('ki').value
        kd = self.get_parameter('kd').value
        
        # Normalize offset to [-1, 1] range
        normalized_offset = center_offset / (image_width / 2)
        
        # PID controller
        error = normalized_offset
        self.integral += error
        derivative = error - self.prev_error
        
        steering_angle = kp * error + ki * self.integral + kd * derivative
        steering_angle = np.clip(steering_angle, -1.0, 1.0)
        
        self.prev_error = error
        
        return steering_angle

    def publish_steering_command(self, steering_angle):
        forward_speed = self.get_parameter('forward_speed').value
        
        twist_msg = Twist()
        twist_msg.linear.x = forward_speed
        twist_msg.angular.z = steering_angle
        
        self.steering_pub.publish(twist_msg)

    def create_debug_image(self, image, left_lane_points, right_lane_points, center_x, center_offset):
        debug_image = image.copy()
        
        if left_lane_points:
            # Gerekli düzenleme: list of tuples to single line
            slopes = [p[0] for p in left_lane_points]
            intercepts = [p[1] for p in left_lane_points]
            weights = [p[2] for p in left_lane_points]
            avg_slope = np.average(slopes, weights=weights)
            avg_intercept = np.average(intercepts, weights=weights)
            
            y1 = image.shape[0]
            y2 = int(image.shape[0] * 0.6)
            x1 = int((y1 - avg_intercept) / avg_slope) if avg_slope != 0 else 0
            x2 = int((y2 - avg_intercept) / avg_slope) if avg_slope != 0 else 0
            
            cv2.line(debug_image, (x1, y1), (x2, y2), (0, 255, 0), 3)

        if right_lane_points:
            # Gerekli düzenleme: list of tuples to single line
            slopes = [p[0] for p in right_lane_points]
            intercepts = [p[1] for p in right_lane_points]
            weights = [p[2] for p in right_lane_points]
            avg_slope = np.average(slopes, weights=weights)
            avg_intercept = np.average(intercepts, weights=weights)
            
            y1 = image.shape[0]
            y2 = int(image.shape[0] * 0.6)
            x1 = int((y1 - avg_intercept) / avg_slope) if avg_slope != 0 else 0
            x2 = int((y2 - avg_intercept) / avg_slope) if avg_slope != 0 else 0
            
            cv2.line(debug_image, (x1, y1), (x2, y2), (0, 255, 0), 3)

        if center_x is not None:
            height = image.shape[0]
            cv2.line(debug_image, (int(center_x), height), (int(center_x), int(height * 0.6)), (255, 0, 0), 3)
        
        image_center = image.shape[1] // 2
        height = image.shape[0]
        cv2.line(debug_image, (image_center, height), (image_center, int(height * 0.6)), (0, 0, 255), 2)
        
        cv2.putText(debug_image, f"Center Offset: {center_offset:.1f}px", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return debug_image

def main(args=None):
    rclpy.init(args=args)
    lane_detector = RobustLaneDetector()
    try:
        rclpy.spin(lane_detector)
    except KeyboardInterrupt:
        pass
    finally:
        lane_detector.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()