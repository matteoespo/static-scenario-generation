#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import csv

from autoware_perception_msgs.msg import DetectedObjects
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import PoseStamped

import tf2_ros
import tf2_geometry_msgs  # This import registers PoseStamped for tf2 transformations.
from rclpy.duration import Duration


class ObjectExtractor(Node):
    def __init__(self):
        super().__init__('object_extraction_node')

        # List to store extracted objects
        self.objects_data = []

        # Create tf2 buffer and listener (which subscribes to /tf internally)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Explicit subscription to /tf (fulfilling your requirement)
        # While the TransformListener subscribes to /tf, keeping this can be useful
        # if you want to perform actions specifically upon receiving a TF message.
        # However, if you only rely on the buffer for transformations, it's redundant.
        # I'll keep it for now based on the user's explicit request.
        self.create_subscription(TFMessage, '/tf', self.tf_callback, 10)

        # Subscribe to detected objects topic
        self.detected_objects_subscription = self.create_subscription(
            DetectedObjects,
            '/perception/object_recognition/detection/objects',
            self.detected_objects_callback,
            10
        )

        self.get_logger().info("Object extractor node started.")

    def tf_callback(self, msg: TFMessage):
        # This callback is optional; the TransformListener already subscribes to /tf.
        self.get_logger().debug("Received a TF message.")

    def detected_objects_callback(self, msg: DetectedObjects):
        # Process each detected object in the message
        for obj in msg.objects:
            # Build a PoseStamped using the object's pose from kinematics.pose_with_covariance.pose
            pose_stamped = PoseStamped()
            pose_stamped.header = msg.header
            # The detected object pose is assumed to be in the frame of the sensor that detected it.
            # It's crucial to use the correct frame_id from the DetectedObject message.
            # Based on the topic echo, the header is at the top level of the DetectedObjects message.
            pose_stamped.header.frame_id = msg.header.frame_id
            pose_stamped.pose = obj.kinematics.pose_with_covariance.pose

            try:
                # Transform the pose to the 'map' frame with a timeout of 0.5 seconds.
                transformed_pose = self.tf_buffer.transform(
                    pose_stamped,
                    'map',
                    timeout=Duration(seconds=0.5)
                )

                # Extract label. Handle cases where classification might be empty.
                label = "N/A"
                if obj.classification:
                    # Assuming the first classification result is the most relevant.
                    label = obj.classification[0].label

                # Extract object ID if available, otherwise use a fallback.
                object_id = obj.id if hasattr(obj, 'id') else -1  # -1 or a similar indicator

                # Extract the fields to store.
                extracted_data = {
                    'timestamp': f"{transformed_pose.header.stamp.sec}.{transformed_pose.header.stamp.nanosec}",
                    'object_id': object_id,
                    'label': label,
                    'x': transformed_pose.pose.position.x,
                    'y': transformed_pose.pose.position.y,
                    'z': transformed_pose.pose.position.z,
                    'orientation_x': transformed_pose.pose.orientation.x,
                    'orientation_y': transformed_pose.pose.orientation.y,
                    'orientation_z': transformed_pose.pose.orientation.z,
                    'orientation_w': transformed_pose.pose.orientation.w
                }
                self.objects_data.append(extracted_data)
                self.get_logger().info(f"Extracted and transformed object (ID: {object_id}, Label: {label}) to map coordinates.")
            except tf2_ros.LookupException as e:
                self.get_logger().warn(f"Could not transform object from frame '{pose_stamped.header.frame_id}' to 'map': {str(e)}")
            except tf2_ros.ConnectivityException as e:
                self.get_logger().warn(f"TF2 connectivity issue: {str(e)}")
            except tf2_ros.ExtrapolationException as e:
                self.get_logger().warn(f"TF2 extrapolation issue for object in frame '{pose_stamped.header.frame_id}': {str(e)}")
            except Exception as e:
                self.get_logger().error(f"An unexpected error occurred during transformation: {str(e)}")

    def write_csv(self, filename='detected_objects.csv'):
        if not self.objects_data:
            self.get_logger().warn("No object data to write to CSV.")
            return

        fieldnames = ['timestamp', 'object_id', 'label',
                      'x', 'y', 'z',
                      'orientation_x', 'orientation_y', 'orientation_z', 'orientation_w']

        try:
            with open(filename, mode='w', newline='') as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.objects_data)  # Use writerows for a list of dicts
            self.get_logger().info(f"CSV file written: {filename} with {len(self.objects_data)} entries.")
        except Exception as e:
            self.get_logger().error(f"Failed to write CSV file: {str(e)}")


def main(args=None):
    rclpy.init(args=args)
    node = ObjectExtractor()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down object extraction node...")
    finally:
        # Write the CSV file with all collected objects before shutting down.
        node.write_csv()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()