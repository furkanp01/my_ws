import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float64MultiArray, String
from geometry_msgs.msg import Twist
import math
from typing import List

class ObstacleResponseNode(Node):
    def __init__(self) -> None:
        super().__init__('obstacle_response_node')

        # --- Parametreler ---
        self.declare_parameter('steer_distance_m', 2.5)
        self.declare_parameter('stop_distance_m', 0.75)
        self.declare_parameter('cruise_wheel_velocity', 5.0) # rad/s
        self.declare_parameter('slow_wheel_velocity', 3.0)   # rad/s
        self.declare_parameter('turn_steering_angle', 0.5)   # rad
        # DEĞİŞİKLİK: Ön tarama açısını 15 dereceye düşürdük
        self.declare_parameter('front_span_deg', 15.0)
        self.declare_parameter('percentile_for_min', 0.1)
        self.declare_parameter('min_valid_readings', 3)

        # cmd_vel için ek parametreler (aracına göre güncelle)
        self.declare_parameter('wheel_radius_m', 0.15)  # m
        self.declare_parameter('wheel_base_m', 0.50)    # m (ön tekerleğin dönme ekseni ile arka aks arası)

        # Parametreleri al
        self.steer_distance_m = self.get_parameter('steer_distance_m').get_parameter_value().double_value
        self.stop_distance_m = self.get_parameter('stop_distance_m').get_parameter_value().double_value
        self.cruise_wheel_velocity = self.get_parameter('cruise_wheel_velocity').get_parameter_value().double_value
        self.slow_wheel_velocity = self.get_parameter('slow_wheel_velocity').get_parameter_value().double_value
        self.turn_steering_angle = self.get_parameter('turn_steering_angle').get_parameter_value().double_value
        # DEĞİŞİKLİK: front_span_deg parametresini de güncelledik
        self.front_span_deg = self.get_parameter('front_span_deg').get_parameter_value().double_value
        self.percentile_for_min = self.get_parameter('percentile_for_min').get_parameter_value().double_value
        self.min_valid_readings = self.get_parameter('min_valid_readings').get_parameter_value().integer_value

        self.wheel_radius_m = self.get_parameter('wheel_radius_m').get_parameter_value().double_value
        self.wheel_base_m = self.get_parameter('wheel_base_m').get_parameter_value().double_value

        # --- Yayıncılar ---
        self.velocity_publisher = self.create_publisher(Float64MultiArray, '/velocity_controller/commands', 10)
        self.position_publisher = self.create_publisher(Float64MultiArray, '/position_controller/commands', 10)
        self.completion_publisher = self.create_publisher(Bool, '/obstacle_avoidance_completed', 10)
        self.status_publisher = self.create_publisher(Bool, '/obstacle_response_status', 10) # For traffic_sign_detector
        self.cmdvel_publisher = self.create_publisher(Twist, '/cmd_vel', 10)  # YENİ: cmd_vel

        # --- Aboneler ---
        self.scan_subscriber = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data
        )
        self.activation_subscriber = self.create_subscription(
            Bool, '/straight_obstacle_detected_signal', self.activation_callback, 10
        )
        self.lane_state_subscriber = self.create_subscription(
            String, '/vehicle/current_lane', self.lane_state_callback, 10
        )

        # --- Durum Değişkenleri ---
        self.is_active = False
        self.sent_stop_command_after_deactivation = True
        self.current_lane = "right" # Varsayılan olarak sağ şeritte başla

        self.get_logger().info("Obstacle Response Node (Reactive) Initialized.")
        self.get_logger().info(f"Stop Distance: {self.stop_distance_m}m, Steer Distance: {self.steer_distance_m}m")
        self.get_logger().info(f"Front Scan Span: {self.front_span_deg} degrees.")


    def lane_state_callback(self, msg: String):
        """Araç şerit durumunu günceller."""
        if msg.data in ["left", "right"]:
            if self.current_lane != msg.data:
                self.get_logger().info(f"Lane state updated from '{self.current_lane}' to '{msg.data}'.")
                self.current_lane = msg.data
        else:
            self.get_logger().warn(f"Received unknown lane state: {msg.data}")

    def activation_callback(self, msg: Bool):
        if msg.data and not self.is_active:
            self.is_active = True
            self.sent_stop_command_after_deactivation = False
            self.get_logger().info("Obstacle Response ACTIVATED. Taking control.")
            # Aktivasyon durumunu traffic_sign_detector'a bildir
            status_msg = Bool()
            status_msg.data = True
            self.status_publisher.publish(status_msg)
        # False mesajı geldiğinde bir şey yapmıyoruz, deaktivasyon scan_callback içinden yönetilecek.

    def stop_robot(self):
        """Robotu durdurur ve direksiyonu düzeltir."""
        # Eski topic'ler
        vel_msg = Float64MultiArray()
        vel_msg.data = [0.0, 0.0]
        self.velocity_publisher.publish(vel_msg)

        pos_msg = Float64MultiArray()
        pos_msg.data = [0.0, 0.0]
        self.position_publisher.publish(pos_msg)

        # cmd_vel de yayınla
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.cmdvel_publisher.publish(twist)

    def _wrap_index(self, index: int, size: int) -> int:
        return index % size if size > 0 else 0

    def _collect_sector(self, ranges: List[float], angle_min: float, angle_increment: float,
                         center_deg: float, span_deg: float) -> List[float]:
        count = len(ranges)
        if count == 0 or angle_increment == 0.0:
            return []

        center_rad = math.radians(center_deg)
        half_span_rad = math.radians(span_deg) / 2.0

        center_index = int(round((center_rad - angle_min) / angle_increment))
        half_width = max(1, int(round(half_span_rad / angle_increment)))

        indices = [self._wrap_index(i, count) for i in range(center_index - half_width, center_index + half_width + 1)]
        sector_values = [ranges[i] for i in indices]
        return [r for r in sector_values if r > 0.0 and not math.isinf(r) and not math.isnan(r)]

    def _robust_min(self, values: List[float], percentile: float) -> float:
        if not values:
            return float('inf')
        sorted_vals = sorted(values)
        idx = max(0, min(len(sorted_vals) - 1, int(len(sorted_vals) * percentile)))
        return sorted_vals[idx]

    def _publish_commands(self, rear_wheel_velocities: List[float], steering_angle: float):
        """Eski topic'lere ve cmd_vel'e komut yayınlar."""
        # 1) Eski topic'ler
        vel_msg = Float64MultiArray()
        vel_msg.data = rear_wheel_velocities
        self.velocity_publisher.publish(vel_msg)

        pos_msg = Float64MultiArray()
        pos_msg.data = [steering_angle, steering_angle]
        self.position_publisher.publish(pos_msg)

        # 2) cmd_vel (bisiklet modeli)
        # v = teker yarıçapı * arka teker(ler) ortalama açısal hız
        v = self.wheel_radius_m * (sum(rear_wheel_velocities) / max(1, len(rear_wheel_velocities)))
        omega = 0.0
        if abs(self.wheel_base_m) > 1e-6:
            omega = v * math.tan(steering_angle) / self.wheel_base_m

        twist = Twist()
        twist.linear.x = float(v)
        twist.angular.z = float(omega)
        self.cmdvel_publisher.publish(twist)

    def scan_callback(self, scan_data: LaserScan) -> None:
        if not self.is_active:
            if not self.sent_stop_command_after_deactivation:
                self.get_logger().info("Deactivated. Sending one final stop command.")
                self.stop_robot()
                self.sent_stop_command_after_deactivation = True
            return

        # SADECE ÖN TARAFI KONTROL EDİYORUZ
        all_front = self._collect_sector(scan_data.ranges, scan_data.angle_min, scan_data.angle_increment, 0.0, self.front_span_deg)

        min_front_distance = self._robust_min(all_front, self.percentile_for_min) if len(all_front) >= self.min_valid_readings else float('inf')

        self.get_logger().info(f"Distances -> Front (15 deg): {min_front_distance:.2f}m")

        # Karar mekanizması
        if min_front_distance <= self.stop_distance_m:
            self.get_logger().warn(f"EMERGENCY: Obstacle within {self.stop_distance_m}m. Stopping.")
            rear_wheel_velocities = [0.0, 0.0]
            steering_angle = 0.0
        
        elif min_front_distance <= self.steer_distance_m:
            self.get_logger().info(f"Obstacle close: Slowing down.")
            
            # Bu durumda sadece yavaşlayıp durmasını istiyoruz, manevra yapmıyoruz.
            # Zira sadece 15 derecelik bir alana bakıyoruz. Manevra için daha geniş bir
            # alana ihtiyacımız olur.
            rear_wheel_velocities = [self.slow_wheel_velocity, self.slow_wheel_velocity]
            steering_angle = 0.0 # Düz gitmeye devam et

        else:
            # Yol açık, manevra tamamlandı
            self.get_logger().info(f"Path is clear (dist: {min_front_distance:.2f}m). Avoidance complete. Returning control.")
            self.stop_robot()

            # Tamamlanma sinyallerini yayınla
            completion_msg = Bool()
            completion_msg.data = True
            self.completion_publisher.publish(completion_msg)

            status_msg = Bool()
            status_msg.data = False  # traffic_sign_detector bunu bekliyor
            self.status_publisher.publish(status_msg)

            # Düğümü bir sonraki sinyale kadar devre dışı bırak
            self.is_active = False
            return  # Bu döngü için komut göndermeyi atla

        # Hız ve pozisyon + cmd_vel komutlarını yayınla
        self._publish_commands(rear_wheel_velocities, steering_angle)

def main(args=None):
    rclpy.init(args=args)
    node = ObstacleResponseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info("Shutting down Obstacle Response Node.")
        if rclpy.ok():
            node.stop_robot()  # Kapanırken robotu durdur
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()