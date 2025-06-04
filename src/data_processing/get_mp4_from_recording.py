import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2
import os
import time

class VideoExtractor(Node):
    """
    Subscribes to a ROS Image topic and saves the frames as a video file.
    """
    def __init__(self):
        super().__init__('video_extractor')

        # Parameters
        self.declare_parameter('image_topic', '/edgar/sensor/camera/basler/frontcenter/image_rect')
        self.declare_parameter('output_dir', 'extracted_videos')
        self.declare_parameter('output_filename', 'output_video.avi')
        self.declare_parameter('fps', 30.0) # Desired output FPS
        self.declare_parameter('codec', 'MJPG') # Codec (e.g., 'MJPG', 'XVID', 'MP4V') - MJPG for .avi often works well.
                                                # Use 'mp4v' or 'X264' for .mp4

        # Get parameter values
        image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self.output_dir = self.get_parameter('output_dir').get_parameter_value().string_value
        output_filename = self.get_parameter('output_filename').get_parameter_value().string_value
        self.fps = self.get_parameter('fps').get_parameter_value().double_value
        codec_str = self.get_parameter('codec').get_parameter_value().string_value

        # INIT
        self.bridge = CvBridge()
        self.video_writer = None
        self.frame_size = None
        self.output_path = os.path.join(self.output_dir, output_filename)
        self.fourcc = cv2.VideoWriter_fourcc(*codec_str) # * unpacks the string

        os.makedirs(self.output_dir, exist_ok=True)
        self.get_logger().info(f"Output directory: {os.path.abspath(self.output_dir)}")
        self.get_logger().info(f"Output video path: {os.path.abspath(self.output_path)}")
        self.get_logger().info(f"Output FPS: {self.fps}")
        self.get_logger().info(f"Output Codec: {codec_str}")


        # Subscription
        qos_profile = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            depth=10
        )
        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            qos_profile
        )
        self.get_logger().info(f"Subscribed to topic: {image_topic}")
        self.frame_count = 0
        # timestamp-based FPS calculation
        # self.last_timestamp = None
        # self.time_diffs = []

    def initialize_video_writer(self, cv_image):
        """Initializes the VideoWriter once frame size is known."""
        if self.frame_size is None:
            height, width = cv_image.shape[:2]
            self.frame_size = (width, height)
            self.get_logger().info(f"Determined frame size (WxH): {self.frame_size}")

        if self.video_writer is None and self.frame_size is not None:
            try:
                self.video_writer = cv2.VideoWriter(
                    self.output_path,
                    self.fourcc,
                    self.fps,
                    self.frame_size,
                    isColor=len(cv_image.shape) > 2 and cv_image.shape[2] == 3
                )
                if not self.video_writer.isOpened():
                     self.get_logger().error(f"Failed to open VideoWriter for path: {self.output_path}")
                     # raise IOError(f"Could not open VideoWriter for {self.output_path}")
                     rclpy.shutdown()
                else:
                    self.get_logger().info(f"VideoWriter initialized successfully for: {self.output_path}")
            except Exception as e:
                self.get_logger().error(f"Error initializing VideoWriter: {e}")
                self.video_writer = None
                rclpy.shutdown()


    def image_callback(self, msg):
        """Processes incoming image messages and writes them to the video file."""
        # Calculate FPS based on message timestamps
        # current_timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        # if self.last_timestamp is not None:
        #     time_diff = current_timestamp - self.last_timestamp
        #     if time_diff > 0: # Avoid division by zero or negative time
        #         self.time_diffs.append(time_diff)
        #         # Optional: Use a moving average of time diffs to estimate FPS
        #         # if len(self.time_diffs) > 30:
        #         #     self.time_diffs.pop(0)
        #         # estimated_fps = 1.0 / (sum(self.time_diffs) / len(self.time_diffs))
        #         # self.get_logger().info(f"Estimated FPS: {estimated_fps:.2f}", throttle_duration_sec=1.0)
        # self.last_timestamp = current_timestamp

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'CV Bridge Error: {e}')
            return
        except Exception as e:
             self.get_logger().error(f'Error converting image: {e}')
             return

        if self.video_writer is None:
            self.initialize_video_writer(cv_image)

        if self.video_writer is not None and self.video_writer.isOpened():
            try:
                self.video_writer.write(cv_image)
                self.frame_count += 1
                if self.frame_count % 100 == 0:
                     self.get_logger().info(f'Written {self.frame_count} frames...')
            except Exception as e:
                 self.get_logger().error(f"Error writing frame {self.frame_count}: {e}")
        elif self.video_writer is None and self.frame_size is None:
             self.get_logger().info("Waiting for first frame to initialize VideoWriter...", throttle_duration_sec=5.0)
        elif self.video_writer is not None and not self.video_writer.isOpened():
             self.get_logger().error("VideoWriter is not open. Cannot write frame.", throttle_duration_sec=5.0)


    def destroy_node(self):
        """Clean up resources."""
        self.get_logger().info("Shutting down and releasing resources...")
        if self.video_writer is not None and self.video_writer.isOpened():
            self.get_logger().info(f"Releasing video writer. Total frames written: {self.frame_count}")
            self.video_writer.release()
        else:
             self.get_logger().info("Video writer was not initialized or already closed.")
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    video_extractor = None
    try:
        video_extractor = VideoExtractor()
        rclpy.spin(video_extractor)
    except KeyboardInterrupt:
        print("Ctrl+C detected, shutting down...")
    except Exception as e:
         if video_extractor:
             video_extractor.get_logger().error(f"An unexpected error occurred: {e}")
         else:
             print(f"An unexpected error occurred during initialization: {e}")
    finally:
        if video_extractor:
            video_extractor.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()