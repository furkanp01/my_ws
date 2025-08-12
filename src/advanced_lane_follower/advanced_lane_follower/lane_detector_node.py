#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32
import cv2
import numpy as np
from cv_bridge import CvBridge
from .Line import Line

# YENİ: QoS profillerini tanımlamak için gereken importlar
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

class LaneDetectorNode(Node):
    def __init__(self):
        super().__init__('advanced_lane_detector_node')
        self.bridge = CvBridge()

        # YENİ: Sensör verileriyle uyumlu bir QoS profili tanımlıyoruz
        # Bu profil, RViz2 ve diğer araçların topic'e kolayca bağlanmasını sağlar.
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        # Görüntü Abonesi (Subscriber) - Gelen verinin QoS'ine uyum sağlaması için güncellendi
        self.subscription = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw', 
            self.image_callback,
            qos_profile) # <-- QoS profili buraya eklendi
        
        # Yayıncılar (Publishers)
        self.offset_pub = self.create_publisher(Float32, '/lane_offset', 10)
        
        # Hata ayıklama yayıncısı, RViz2'nin görmesi için QoS profili ile oluşturuldu
        self.debug_image_pub = self.create_publisher(
            Image, 
            '/lane_detection_debug', 
            qos_profile) # <-- EN ÖNEMLİ DEĞİŞİKLİK BURADA
            
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Parametreler
        self.declare_parameter('ym_per_pix', 30/720)
        self.declare_parameter('xm_per_pix', 3.7/700)
        self.declare_parameter('forward_speed', 0.3)
        self.declare_parameter('steering_gain', 1.5)

        # Görüntü işleme için gerekli değişkenler
        self.left_line = Line()
        self.right_line = Line()
        self.M = None
        self.Minv = None
        self.camera_frame_id = 'camera_link' # Varsayılan bir frame_id

        self.get_logger().info("Advanced Lane Detector Node (with QoS fix) has been started.")

    def image_callback(self, msg):
        try:
            # Gelen mesajın frame_id'sini alıyoruz, böylece TF uyumlu olur
            self.camera_frame_id = msg.header.frame_id

            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            processed_image, steer_cmd = self.process_image(cv_image)

            # Hata ayıklama görüntüsünü yayınla
            debug_msg = self.bridge.cv2_to_imgmsg(processed_image, "bgr8")
            
            # Mesajın header'ını gelen görüntüyle aynı yapıyoruz
            debug_msg.header.stamp = self.get_clock().now().to_msg()
            debug_msg.header.frame_id = self.camera_frame_id
            
            self.debug_image_pub.publish(debug_msg)
            
            # Kontrol komutunu yayınla
            twist_msg = Twist()
            twist_msg.linear.x = self.get_parameter('forward_speed').value
            twist_msg.angular.z = steer_cmd
            self.cmd_vel_pub.publish(twist_msg)

        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")
    
    # --- (process_image ve diğer yardımcı fonksiyonlar burada, onlar değişmedi) ---
    def process_image(self, image):
        undist = self.undistort(image)
        result, steer_angle = self.pipeline(undist)
        return result, steer_angle
    
    def undistort(self, img):
        return img

    def pipeline(self, img, s_thresh=(170, 255), sx_thresh=(20, 100)):
        img = np.copy(img)
        hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
        s_channel = hls[:,:,2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        abs_sobelx = np.absolute(sobelx)
        scaled_sobel = np.uint8(255*abs_sobelx/np.max(abs_sobelx))
        sxbinary = np.zeros_like(scaled_sobel)
        sxbinary[(scaled_sobel >= sx_thresh[0]) & (scaled_sobel <= sx_thresh[1])] = 1
        s_binary = np.zeros_like(s_channel)
        s_binary[(s_channel >= s_thresh[0]) & (s_channel <= s_thresh[1])] = 1
        combined_binary = np.zeros_like(sxbinary)
        combined_binary[(s_binary == 1) | (sxbinary == 1)] = 1
        warped, M, Minv = self.corners_unwarp(combined_binary, nx=9, ny=6)
        
        if not self.left_line.detected or not self.right_line.detected:
            ret = self.find_lane_pixels(warped)
        else:
            ret = self.search_around_poly(warped)

        if ret.get('left_fit') is None or ret.get('right_fit') is None or not self.left_line.detected or not self.right_line.detected:
             self.get_logger().warn("Lanes not detected in this frame.", throttle_duration_sec=1)
             return img, 0.0
        
        final_image, steer_cmd = self.draw_on_road(img, warped, Minv, ret)
        return final_image, steer_cmd

    def corners_unwarp(self, img, nx, ny):
        if self.M is None or self.Minv is None:
            h, w = img.shape[:2]
            src = np.float32([
                [w * 0.45, h * 0.65], [w * 0.55, h * 0.65],
                [w * 0.85, h], [w * 0.15, h]
            ])
            dst = np.float32([
                [w * 0.2, 0], [w * 0.8, 0],
                [w * 0.8, h], [w * 0.2, h]
            ])
            self.M = cv2.getPerspectiveTransform(src, dst)
            self.Minv = cv2.getPerspectiveTransform(dst, src)
        warped = cv2.warpPerspective(img, self.M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR)
        return warped, self.M, self.Minv

    def find_lane_pixels(self, binary_warped):
        histogram = np.sum(binary_warped[binary_warped.shape[0]//2:,:], axis=0)
        out_img = np.dstack((binary_warped, binary_warped, binary_warped))*255
        midpoint = int(histogram.shape[0]//2)
        leftx_base = np.argmax(histogram[:midpoint])
        rightx_base = np.argmax(histogram[midpoint:]) + midpoint
        nwindows = 9
        margin = 100
        minpix = 50
        window_height = int(binary_warped.shape[0]//nwindows)
        nonzero = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])
        leftx_current = leftx_base
        rightx_current = rightx_base
        left_lane_inds, right_lane_inds = [], []
        for window in range(nwindows):
            win_y_low = binary_warped.shape[0] - (window+1)*window_height
            win_y_high = binary_warped.shape[0] - window*window_height
            win_xleft_low, win_xleft_high = leftx_current - margin, leftx_current + margin
            win_xright_low, win_xright_high = rightx_current - margin, rightx_current + margin
            good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
            (nonzerox >= win_xleft_low) &  (nonzerox < win_xleft_high)).nonzero()[0]
            good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
            (nonzerox >= win_xright_low) &  (nonzerox < win_xright_high)).nonzero()[0]
            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)
            if len(good_left_inds) > minpix:
                leftx_current = int(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > minpix:        
                rightx_current = int(np.mean(nonzerox[good_right_inds]))
        try:
            left_lane_inds = np.concatenate(left_lane_inds)
            right_lane_inds = np.concatenate(right_lane_inds)
        except ValueError:
            pass
        leftx, lefty = nonzerox[left_lane_inds], nonzeroy[left_lane_inds] 
        rightx, righty = nonzerox[right_lane_inds], nonzeroy[right_lane_inds]
        self.left_line.add_fit(lefty, leftx)
        self.right_line.add_fit(righty, rightx)
        return {'left_fit': self.left_line.current_fit, 'right_fit': self.right_line.current_fit, 'nonzerox': nonzerox, 'nonzeroy': nonzeroy, 'out_img': out_img, 'left_lane_inds': left_lane_inds, 'right_lane_inds': right_lane_inds}

    def search_around_poly(self, binary_warped):
        margin = 100
        left_fit, right_fit = self.left_line.current_fit, self.right_line.current_fit
        nonzero = binary_warped.nonzero()
        nonzeroy, nonzerox = np.array(nonzero[0]), np.array(nonzero[1])
        left_lane_inds = ((nonzerox > (left_fit[0]*(nonzeroy**2) + left_fit[1]*nonzeroy + left_fit[2] - margin)) & (nonzerox < (left_fit[0]*(nonzeroy**2) + left_fit[1]*nonzeroy + left_fit[2] + margin)))
        right_lane_inds = ((nonzerox > (right_fit[0]*(nonzeroy**2) + right_fit[1]*nonzeroy + right_fit[2] - margin)) & (nonzerox < (right_fit[0]*(nonzeroy**2) + right_fit[1]*nonzeroy + right_fit[2] + margin)))
        leftx, lefty = nonzerox[left_lane_inds], nonzeroy[left_lane_inds] 
        rightx, righty = nonzerox[right_lane_inds], nonzeroy[right_lane_inds]
        self.left_line.add_fit(lefty, leftx)
        self.right_line.add_fit(righty, rightx)
        out_img = np.dstack((binary_warped, binary_warped, binary_warped))*255
        return {'left_fit': self.left_line.current_fit, 'right_fit': self.right_line.current_fit, 'nonzerox': nonzerox, 'nonzeroy': nonzeroy, 'out_img': out_img, 'left_lane_inds': left_lane_inds, 'right_lane_inds': right_lane_inds}
    
    def draw_on_road(self, img, warped, Minv, ret):
        ym_per_pix, xm_per_pix = self.get_parameter('ym_per_pix').value, self.get_parameter('xm_per_pix').value
        left_fit, right_fit = ret['left_fit'], ret['right_fit']
        h,w = img.shape[:2]
        ploty = np.linspace(0, h-1, h)
        left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
        right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]
        warp_zero = np.zeros_like(warped).astype(np.uint8)
        color_warp = np.dstack((warp_zero, warp_zero, warp_zero))
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
        pts = np.hstack((pts_left, pts_right))
        cv2.fillPoly(color_warp, np.int32([pts]), (0,255, 0))
        newwarp = cv2.warpPerspective(color_warp, Minv, (w, h)) 
        result = cv2.addWeighted(img, 1, newwarp, 0.3, 0)
        y_eval = np.max(ploty)
        left_curverad = ((1 + (2*left_fit[0]*y_eval*ym_per_pix + left_fit[1])**2)**1.5) / np.absolute(2*left_fit[0])
        right_curverad = ((1 + (2*right_fit[0]*y_eval*ym_per_pix + right_fit[1])**2)**1.5) / np.absolute(2*right_fit[0])
        center_of_lane = (left_fitx[-1] + right_fitx[-1]) / 2
        offset_pixels = (w / 2) - center_of_lane
        offset_meters = offset_pixels * xm_per_pix
        cv2.putText(result, 'Curvature = %d(m)' % ((left_curverad + right_curverad)/2), (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.putText(result, 'Offset = %.2fm' % (offset_meters), (50,100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        steering_gain = self.get_parameter('steering_gain').value
        steer_cmd = -1 * steering_gain * offset_meters
        return result, steer_cmd

def main(args=None):
    rclpy.init(args=args)
    node = LaneDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
