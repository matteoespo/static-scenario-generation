import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import tf2_ros
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
import tf2_geometry_msgs # Required for transforming geometry_msgs with tf2
from geometry_msgs.msg import PoseStamped # For creating the pose to transform

# --- IMPORTANT: Using Autoware message types based on your 'echo' output ---
# Make sure you have this package installed (e.g., ros-<distro>-autoware-auto-perception-msgs)
from autoware_perception_msgs.msg import DetectedObjects, DetectedObject

import csv
import os
from datetime import datetime

# Define the target frame for coordinate transformation
TARGET_FRAME = 'map'

class ObjectTransformerLogger(Node):

    def __init__(self):
        super().__init__('object_transformer_logger_autoware') # Renamed node slightly

        # --- Parameters ---
        self.declare_parameter('output_csv_file', 'detected_objects_transformed_autoware.csv')
        self.csv_filename = self.get_parameter('output_csv_file').get_parameter_value().string_value
        self.declare_parameter('tf_timeout_sec', 1.0)
        self.tf_timeout = Duration(seconds=self.get_parameter('tf_timeout_sec').get_parameter_value().double_value)
        self.declare_parameter('detection_topic', '/perception/object_recognition/detection/objects')
        detection_topic_name = self.get_parameter('detection_topic').get_parameter_value().string_value

        # --- TF Listener Setup ---
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.get_logger().info("TF2 Buffer and Listener initialized.")

        # --- Data Storage ---
        self.all_objects_data = [] # List to store dicts of object data
        # Define the header for the CSV file - updated for orientation
        self.csv_header = [
            'timestamp_sec', 'timestamp_nanosec', 'detection_frame_id',
            'object_label', # Using label from classification
            'existence_probability',
            'original_pos_x', 'original_pos_y', 'original_pos_z',
            'original_orient_x', 'original_orient_y', 'original_orient_z', 'original_orient_w',
            'map_pos_x', 'map_pos_y', 'map_pos_z',
            'map_orient_x', 'map_orient_y', 'map_orient_z', 'map_orient_w',
            'transform_successful'
        ]

        # --- Subscription Setup ---
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT, # Match publisher if possible
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Use the Autoware message type for subscription
        self.subscription = self.create_subscription(
            DetectedObjects, # Changed message type
            detection_topic_name,
            self.detection_callback,
            qos_profile
        )
        self.get_logger().info(f"Subscribed to {detection_topic_name} (expecting DetectedObjects)")

        # --- Shutdown Hook ---
        rclpy.get_default_context().on_shutdown(self.save_to_csv)
        self.get_logger().info(f"Data will be saved to {self.csv_filename} on shutdown (Ctrl+C).")


    def detection_callback(self, msg: DetectedObjects): # Updated type hint
        """
        Callback function for processing incoming Autoware object detections.
        Transforms coordinates and stores data.
        """
        self.get_logger().debug(f"Received detection message with {len(msg.objects)} objects.")
        detection_time = msg.header.stamp
        source_frame = msg.header.frame_id

        if not source_frame:
             self.get_logger().warn("Received detection message with empty header.frame_id. Cannot transform.")
             return

        for detection in msg.objects: # Iterate through 'objects' field
            # --- Extract Basic Info ---
            object_label_int = -1 # Default invalid label
            if detection.classification: # Check if classification list is not empty
                 # Use the label from the first classification entry
                 object_label_int = detection.classification[0].label
            else:
                 self.get_logger().debug("Detection received with empty classification list.")

            existence_prob = detection.existence_probability

            # Get pose from kinematics
            original_pose = detection.kinematics.pose_with_covariance.pose
            original_pos = original_pose.position
            original_orient = original_pose.orientation

            # --- Prepare Pose for Transformation ---
            pose_stamped = PoseStamped()
            pose_stamped.header.stamp = detection_time
            pose_stamped.header.frame_id = source_frame
            pose_stamped.pose.position = original_pos
            pose_stamped.pose.orientation = original_orient # Include orientation

            # --- Attempt Transformation ---
            transformed_pose_stamped = None # Use PoseStamped for transform result
            transform_success = False
            map_pos_x, map_pos_y, map_pos_z = None, None, None
            map_orient_x, map_orient_y, map_orient_z, map_orient_w = None, None, None, None

            try:
                # Transform the PoseStamped to the TARGET_FRAME at the time of detection
                transformed_pose_stamped = self.tf_buffer.transform(
                    pose_stamped,
                    TARGET_FRAME,
                    timeout=self.tf_timeout
                )
                # Extract transformed position and orientation
                transformed_pos = transformed_pose_stamped.pose.position
                transformed_orient = transformed_pose_stamped.pose.orientation
                map_pos_x = transformed_pos.x
                map_pos_y = transformed_pos.y
                map_pos_z = transformed_pos.z
                map_orient_x = transformed_orient.x
                map_orient_y = transformed_orient.y
                map_orient_z = transformed_orient.z
                map_orient_w = transformed_orient.w

                transform_success = True
                self.get_logger().debug(f"Successfully transformed object with label {object_label_int} to {TARGET_FRAME} frame.")

            except (LookupException, ConnectivityException, ExtrapolationException) as e:
                self.get_logger().warn(
                    f"Could not transform object label {object_label_int} from '{source_frame}' "
                    f"to '{TARGET_FRAME}' at time {detection_time.sec}.{detection_time.nanosec}: {e}"
                )
            except Exception as e:
                 self.get_logger().error(f"An unexpected error occurred during transformation: {e}")


            # --- Store Data ---
            object_data = {
                'timestamp_sec': detection_time.sec,
                'timestamp_nanosec': detection_time.nanosec,
                'detection_frame_id': source_frame,
                'object_label': object_label_int, # Store the integer label
                'existence_probability': existence_prob,
                'original_pos_x': original_pos.x,
                'original_pos_y': original_pos.y,
                'original_pos_z': original_pos.z,
                'original_orient_x': original_orient.x,
                'original_orient_y': original_orient.y,
                'original_orient_z': original_orient.z,
                'original_orient_w': original_orient.w,
                'map_pos_x': map_pos_x,
                'map_pos_y': map_pos_y,
                'map_pos_z': map_pos_z,
                'map_orient_x': map_orient_x,
                'map_orient_y': map_orient_y,
                'map_orient_z': map_orient_z,
                'map_orient_w': map_orient_w,
                'transform_successful': transform_success
            }
            self.all_objects_data.append(object_data)


    def save_to_csv(self):
        """
        Saves the collected object data to a CSV file.
        Called automatically on node shutdown.
        """
        self.get_logger().info("Shutdown signal received, saving data to CSV...")
        if not self.all_objects_data:
            self.get_logger().info("No object data collected, CSV file will not be created.")
            return

        try:
            output_dir = os.path.dirname(self.csv_filename)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
                self.get_logger().info(f"Created directory: {output_dir}")

            with open(self.csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.csv_header)
                writer.writeheader()
                writer.writerows(self.all_objects_data)
            self.get_logger().info(f"Successfully saved {len(self.all_objects_data)} records to {self.csv_filename}")

        except IOError as e:
            self.get_logger().error(f"Could not write to CSV file {self.csv_filename}: {e}")
        except Exception as e:
            self.get_logger().error(f"An unexpected error occurred during CSV writing: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ObjectTransformerLogger()
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("Ctrl+C pressed.")
    except Exception as e:
         if node:
              node.get_logger().error(f"Unhandled exception in main loop: {e}")
         else:
              print(f"Unhandled exception before node initialization: {e}")
    finally:
        if node:
             # Shutdown hook should handle saving, destroy node explicitly
             node.destroy_node()
        if rclpy.ok():
             rclpy.shutdown()
        print("ROS Cleanup complete.")


if __name__ == '__main__':
    main()