import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, LaserScan
import message_filters
from cv_bridge import CvBridge
import cv2
import torch
import numpy as np
import os
import time
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import Bool, String
from robotaksi_interfaces.msg import TrafficSignDetection

try:
    from ultralytics import YOLO
except ImportError:
    print("Uyarı: Ultralytics kütüphanesi bulunamadı. Lütfen 'pip install ultralytics' ile kurun.")
    exit()

class TrafficSignDetector(Node):
    def __init__(self):
        super().__init__('traffic_sign_detector_node')

        # --- Parametre Deklarasyonları ---
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('model_path', 'default_model_path_will_be_set_below')
        self.declare_parameter('camera_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('depth_camera_topic', '/camera_depth/depth/image_raw')
        self.declare_parameter('depth_info_topic', '/camera_depth/camera_info')
        self.declare_parameter('detection_image_topic', '/robotaksi/traffic_sign_detections_image')
        self.declare_parameter('detection_msg_topic', '/robotaksi/traffic_sign_detections')
        self.declare_parameter('display_image', True)
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('iou_threshold', 0.45)
        
        # Levha tetikleme mesafeleri
        self.declare_parameter('pedestrian_crossing_trigger_distance', 10.0)
        self.declare_parameter('bus_stop_trigger_distance', 5.0)
        self.declare_parameter('park_sign_trigger_distance', 10.0)
        self.declare_parameter('no_parking_sign_trigger_distance', 5.0)
        self.declare_parameter('right_turn_sign_trigger_distance', 4.0)
        
        # Lidar tabanlı engel algılama parametreleri
        self.declare_parameter('straight_obstacle_trigger_distance', 2.5)
        self.declare_parameter('enable_straight_obstacle_detection', True)
        self.declare_parameter('straight_obstacle_cooldown_s', 10.0)

        # --- Parametre Değerlerini Alma ---
        self.scan_topic = self.get_parameter('scan_topic').get_parameter_value().string_value
        self.camera_topic = self.get_parameter('camera_topic').get_parameter_value().string_value
        self.depth_camera_topic = self.get_parameter('depth_camera_topic').get_parameter_value().string_value
        self.depth_info_topic = self.get_parameter('depth_info_topic').get_parameter_value().string_value
        self.detection_image_topic = self.get_parameter('detection_image_topic').get_parameter_value().string_value
        self.detection_msg_topic = self.get_parameter('detection_msg_topic').get_parameter_value().string_value
        self.display_image = self.get_parameter('display_image').get_parameter_value().bool_value
        self.confidence_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        self.iou_threshold = self.get_parameter('iou_threshold').get_parameter_value().double_value

        self.pedestrian_crossing_trigger_distance = self.get_parameter('pedestrian_crossing_trigger_distance').get_parameter_value().double_value
        self.bus_stop_trigger_distance = self.get_parameter('bus_stop_trigger_distance').get_parameter_value().double_value
        self.park_sign_trigger_distance = self.get_parameter('park_sign_trigger_distance').get_parameter_value().double_value
        self.no_parking_sign_trigger_distance = self.get_parameter('no_parking_sign_trigger_distance').get_parameter_value().double_value
        self.right_turn_sign_trigger_distance = self.get_parameter('right_turn_sign_trigger_distance').get_parameter_value().double_value

        self.straight_obstacle_trigger_distance = self.get_parameter('straight_obstacle_trigger_distance').get_parameter_value().double_value
        self.enable_straight_obstacle_detection = self.get_parameter('enable_straight_obstacle_detection').get_parameter_value().bool_value
        self.straight_obstacle_cooldown_s = self.get_parameter('straight_obstacle_cooldown_s').get_parameter_value().double_value

        # --- Publisher'lar ---
        self.image_publisher_ = self.create_publisher(Image, self.detection_image_topic, 10)
        self.detection_publisher_ = self.create_publisher(TrafficSignDetection, self.detection_msg_topic, 10)
        self.bus_stop_signal_publisher = self.create_publisher(Bool, '/bus_stop_detected_signal', 10)
        self.park_sign_signal_publisher = self.create_publisher(Bool, '/park_sign_detected_signal', 10)
        self.no_parking_sign_signal_publisher = self.create_publisher(Bool, '/no_parking_sign_detected_signal', 10)
        self.right_turn_sign_signal_publisher = self.create_publisher(Bool, '/right_turn_detected_signal', 10)
        self.straight_obstacle_detected_publisher = self.create_publisher(Bool, '/straight_obstacle_detected_signal', 10)
        self.lane_state_publisher = self.create_publisher(String, '/vehicle/current_lane', 10)

        # --- Subscriber'lar ---
        # Lidar
        self.lidar_scan_subscription = self.create_subscription(LaserScan, self.scan_topic, self.lidar_scan_callback, 10)
        # Kameralar (Senkronize)
        self.rgb_sub = message_filters.Subscriber(self, Image, self.camera_topic)
        self.depth_sub = message_filters.Subscriber(self, Image, self.depth_camera_topic)
        self.depth_info_sub = message_filters.Subscriber(self, CameraInfo, self.depth_info_topic)
        self.ts = message_filters.TimeSynchronizer([self.rgb_sub, self.depth_sub, self.depth_info_sub], 10)
        self.ts.registerCallback(self.synced_callback)

        # --- Model Yükleme ---
        package_share_directory = get_package_share_directory('model_launcher')
        default_model_full_path = os.path.join(package_share_directory, 'models', 'model.pt')
        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        if self.model_path == 'default_model_path_will_be_set_below':
            self.model_path = default_model_full_path
        
        self.bridge = CvBridge()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            self.get_logger().info(f'YOLOv8 modeli başarıyla yüklendi: {self.model_path} -> Cihaz: {self.device}')
        except Exception as e:
            self.get_logger().error(f"YOLOv8 modeli yüklenirken hata oluştu: {e}")
            rclpy.shutdown()
            return

        # --- Sınıf ve Durum Değişkenleri ---
        self.class_names = ['donel kavsak', 'dur tabelasi', 'durak', 'engelli park', 'girilmez', 'iki yonlu yol', 'ileri mecburi', 'ileri ve saga mecburi yon', 'ileri ve sola mecburi yon', 'ileriden saga mecburi yon', 'ileriden sola mecburi yon', 'isikli isaret cihazi', 'kirmizi isik', 'park', 'park yapilmaz', 'sag seridin sonu', 'saga donulmez', 'saga_don', 'sagdan gidiniz', 'serit duzenleme levhasi', 'sol seridin sonu', 'saga_don', 'sola mecburi', 'tunel', 'tasit trafigine kapali', 'tunel', 'yaya gecidi', 'yesil isik']
        self.depth_scale = 1.0
        self.is_pedestrian_crossing_near_and_triggered = False
        self.is_bus_stop_triggered = False
        self.is_park_sign_triggered = False
        self.is_no_parking_sign_triggered = False
        self.is_right_turn_sign_triggered = False
        self.is_straight_obstacle_triggered = False
        self.last_straight_obstacle_trigger_time = 0.0
        self.lane_following_active = True # Yeni durum değişkeni
        self.current_lane = "right" # Başlangıç şeridi sağ

        # HSV road mask (currently unused in active logic but kept for potential future use)
        self.lower_road_hsv = np.array([0, 0, 50])
        self.upper_road_hsv = np.array([180, 50, 150])

        self.get_logger().info('--- Trafik Levhası Algılama Düğümü Başlatıldı ---')
        self.get_logger().info(f'Lidar topic: {self.scan_topic}')
        self.get_logger().info(f'RGB Kamera topic: {self.camera_topic}')
        self.get_logger().info(f'Düz Engel Tetikleme Mesafesi: {self.straight_obstacle_trigger_distance:.2f}m')
        self.get_logger().info(f'Düz Engel Algılama Etkin: {self.enable_straight_obstacle_detection}')
        self.get_logger().info('-------------------------------------------------')

        # --- Durum Kontrol Subscriber'ları ---
        self.obstacle_response_status_sub = self.create_subscription(
            Bool,
            '/obstacle_response_status',
            self.obstacle_response_status_callback,
            10
        )

        # Şerit durumunu periyodik olarak yayınlamak için zamanlayıcı
        self.lane_state_publish_timer = self.create_timer(1.0, self.publish_lane_state_callback)

    def publish_lane_state_callback(self):
        """Mevcut şerit durumunu periyodik olarak yayınlar."""
        msg = String()
        msg.data = self.current_lane
        self.lane_state_publisher.publish(msg)

    def obstacle_response_status_callback(self, msg):
        """
        obstacle_response_node'dan gelen durumu dinler.
        False gelirse, engel görevi bitmiş ve şerit takibine dönülebilir demektir.
        """
        if not msg.data and not self.lane_following_active:
            self.get_logger().info("Obstacle response tamamlandı. Şerit takibine geri dönülüyor.")
            self.lane_following_active = True
            self.current_lane = "right" # Sağ şeride dönüldü
            self.get_logger().info("DURUM: Şerit 'right' olarak değiştirildi.")
            # Lane following'i tekrar aktive etmek için bir mesaj yayınlayabiliriz,
            # ancak şimdilik sadece dahili durumu güncelliyoruz.
            # Gerekirse buraya bir publisher eklenebilir.

    def lidar_scan_callback(self, scan_msg):
        if not self.enable_straight_obstacle_detection:
            return

        valid_ranges = [r for r in scan_msg.ranges if scan_msg.range_min < r < scan_msg.range_max]
        if not valid_ranges:
            return
        
        min_distance = min(valid_ranges)
        current_time = time.time()

        # Sadece şerit takibi aktifken engel algıla
        if self.lane_following_active:
            if min_distance < self.straight_obstacle_trigger_distance:
                if not self.is_straight_obstacle_triggered or (current_time - self.last_straight_obstacle_trigger_time >= self.straight_obstacle_cooldown_s):
                    bool_msg = Bool()
                    bool_msg.data = True
                    self.straight_obstacle_detected_publisher.publish(bool_msg)
                    self.get_logger().info(f"LIDAR: Engel Algılandı! Mesafe: {min_distance:.2f}m. Lane Following durduruluyor, Obstacle Response başlatılıyor.")
                    self.is_straight_obstacle_triggered = True
                    self.last_straight_obstacle_trigger_time = current_time
                    self.lane_following_active = False # Şerit takibini durdur
                    self.current_lane = "left" # Sol şeride geçildi
                    self.get_logger().info("DURUM: Şerit 'left' olarak değiştirildi.")
        elif self.is_straight_obstacle_triggered:
            # Bu blok artık obstacle_response_status_callback tarafından yönetiliyor.
            # Engel temizlendiğinde otomatik olarak False göndermek yerine,
            # obstacle_response'un bittiğini bildirmesini bekleyeceğiz.
            # Ancak yine de bir güvenlik önlemi olarak, engel ortadan kalktığında
            # ve bir süre sonra hala response bitmediyse bir şeyler yapılabilir.
            # Şimdilik bu kısmı pasif bırakıyoruz.
            pass

    def synced_callback(self, rgb_msg, depth_msg, depth_info_msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            if depth_msg.encoding == "32FC1":
                depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
                self.depth_scale = 1.0
            elif depth_msg.encoding == "16UC1":
                depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
                self.depth_scale = 0.001
            else:
                self.get_logger().error(f"Desteklenmeyen derinlik görüntüsü kodlaması: {depth_msg.encoding}")
                return
            if cv_image.shape[:2] != depth_image.shape[:2]:
                depth_image = cv2.resize(depth_image, (cv_image.shape[1], cv_image.shape[0]), interpolation=cv2.INTER_NEAREST)
        except Exception as e:
            self.get_logger().error(f'Görüntü dönüştürme hatası: {e}')
            return

        predictions = self.model.predict(cv_image, conf=self.confidence_threshold, iou=self.iou_threshold, verbose=False)
        processed_detections = self.postprocess_detections(predictions)
        output_image = cv_image.copy()

        pedestrian_crossing_found = False
        bus_stop_found = False
        park_sign_found = False
        no_parking_sign_found = False
        right_turn_sign_found = False

        for det in processed_detections:
            x1, y1, x2, y2 = det['box']
            label = det['label']
            
            depth_roi = depth_image[y1:y2, x1:x2]
            valid_depths = depth_roi[(depth_roi > 0) & np.isfinite(depth_roi)]
            
            distance_m = float('inf')
            if len(valid_depths) > 0:
                distance_m = np.median(valid_depths) * self.depth_scale
            
            output_image = self.draw_detections(output_image, [det], distance_m)

            if label == "yaya_gecidi":
                pedestrian_crossing_found = True
                if distance_m < self.pedestrian_crossing_trigger_distance and not self.is_pedestrian_crossing_near_and_triggered:
                    self.publish_detection("Yaya Geçidi", det['confidence'], distance_m, is_pedestrian=True)
                    self.is_pedestrian_crossing_near_and_triggered = True
            
            elif label == "durak":
                bus_stop_found = True
                if distance_m < self.bus_stop_trigger_distance and not self.is_bus_stop_triggered:
                    self.publish_bool_signal(self.bus_stop_signal_publisher, True, "Durak", distance_m)
                    self.is_bus_stop_triggered = True

            elif label in ["park", "engelli park"]:
                park_sign_found = True
                if distance_m < self.park_sign_trigger_distance and not self.is_park_sign_triggered:
                    self.publish_bool_signal(self.park_sign_signal_publisher, True, "Park", distance_m)
                    self.is_park_sign_triggered = True

            elif label == "park yapilmaz":
                no_parking_sign_found = True
                if distance_m < self.no_parking_sign_trigger_distance and not self.is_no_parking_sign_triggered:
                    self.publish_bool_signal(self.no_parking_sign_signal_publisher, True, "Park Yapılmaz", distance_m)
                    self.is_no_parking_sign_triggered = True

            elif label == "saga_don":
                right_turn_sign_found = True
                if distance_m < self.right_turn_sign_trigger_distance and not self.is_right_turn_sign_triggered:
                    self.publish_bool_signal(self.right_turn_sign_signal_publisher, True, "Sağa Dön", distance_m)
                    self.is_right_turn_sign_triggered = True

        # Durum bayraklarını sıfırlama
        if not pedestrian_crossing_found and self.is_pedestrian_crossing_near_and_triggered:
            self.is_pedestrian_crossing_near_and_triggered = False
            self.get_logger().info("Yaya Geçidi temizlendi.")
        if not right_turn_sign_found and self.is_right_turn_sign_triggered:
            self.is_right_turn_sign_triggered = False
            self.publish_bool_signal(self.right_turn_sign_signal_publisher, False, "Sağa Dön", float('inf'))
            self.get_logger().info("Sağa Dön temizlendi.")
            

        # Görüntü yayınlama ve görselleştirme
        if self.display_image:
            cv2.imshow("Traffic Sign Detections", output_image)
            cv2.waitKey(1)
        self.image_publisher_.publish(self.bridge.cv2_to_imgmsg(output_image, encoding='bgr8'))

    def publish_detection(self, label, confidence, distance, is_pedestrian=False):
        msg = TrafficSignDetection()
        msg.label = label
        msg.confidence = confidence
        msg.distance = distance
        msg.is_pedestrian_crossing = is_pedestrian
        self.detection_publisher_.publish(msg)
        self.get_logger().info(f"KAMERA: {label} Algılandı! Mesafe: {distance:.2f}m. Mesaj yayınlandı.")

    def publish_bool_signal(self, publisher, data, label, distance):
        msg = Bool()
        msg.data = data
        publisher.publish(msg)
        if data:
            self.get_logger().info(f"KAMERA: {label} Algılandı! Mesafe: {distance:.2f}m. Sinyal -> TRUE")
        else:
            self.get_logger().info(f"KAMERA: {label} temizlendi. Sinyal -> FALSE")

    def postprocess_detections(self, predictions):
        detections = []
        for r in predictions:
            if r.boxes is not None:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    detections.append({
                        'box': [x1, y1, x2, y2],
                        'confidence': conf,
                        'class_id': cls,
                        'label': self.class_names[cls] if cls < len(self.class_names) else 'unknown'
                    })
        return detections

    def draw_detections(self, image, detections, distance_m=None):
        for det in detections:
            x1, y1, x2, y2 = det['box']
            label = det.get('label', '')
            confidence = det.get('confidence', 0)
            display_text = f"{label} {confidence:.2f}"
            if distance_m is not None and distance_m != float('inf'):
                display_text += f" ({distance_m:.2f}m)"
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, display_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return image

def main(args=None):
    rclpy.init(args=args)
    node = TrafficSignDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroy_all_windows()

if __name__ == '__main__':
    main()
