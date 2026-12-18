#include "auv_mapping/object_map_tf_server_ros.hpp"

#include <numeric>

// #include <auv_msgs/srv/set_object_transform.hpp>
// #include <geometry_msgs/msg/transform_stamped.hpp>
// #include "rclcpp/rclcpp.hpp"
// #include <std_srvs/srv/empty.hpp>
// #include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
// #include <tf2_ros/transform_broadcaster.hpp>
// #include <tf2_ros/transform_listener.hpp>

// #include <cmath>
// #include <memory>
// #include <mutex>
// #include <numeric>
// #include <optional>
// #include <string>
// #include <unordered_map>
// #include <vector>

// #include "auv_mapping/object_position_filter.hpp"

namespace auv_mapping {

ObjectMapTFServerROS::ObjectMapTFServerROS(const rclcpp::Node::SharedPtr &nh)
    : nh_{nh},
      tf_buffer_{nh->get_clock(), tf2::durationFromSec(60.0)},
      tf_listener_{tf_buffer_},
      rate_{10.0},
      distance_threshold_squared_{16.0},
      static_frame_{""},
      tf_broadcaster_{*nh} {
  static_frame_ = nh_->declare_parameter<std::string>("static_frame", "odom");
  rate_ = nh_->declare_parameter<double>("rate", 10.0);

  double distance_threshold_ =
      nh_->declare_parameter<double>("distance_threshold", 4.0);
  distance_threshold_squared_ = std::pow(distance_threshold_, 2);

  base_link_frame_ =
      nh_->declare_parameter<std::string>("base_link_frame", "taluy/base_link");

  service_ = nh_->create_service<auv_msgs::srv::SetObjectTransform>(
      "set_object_transform",
      [this](
          const std::shared_ptr<auv_msgs::srv::SetObjectTransform::Request> req,
          std::shared_ptr<auv_msgs::srv::SetObjectTransform::Response> res) {
        set_transform_handler(*req, *res);
      },
      // many nodes call this many times a second: never drop a request
      rclcpp::ServicesQoS().keep_all());

  fixed_transform_sub_ =
      nh_->create_subscription<geometry_msgs::msg::TransformStamped>(
          "fixed_object_transforms", rclcpp::QoS(rclcpp::KeepAll()).reliable(),
          std::bind(&ObjectMapTFServerROS::fixed_transform_callback, this,
                    std::placeholders::_1));

  clear_service_ = nh_->create_service<std_srvs::srv::Trigger>(
      "clear_object_transforms",
      [this](const std::shared_ptr<std_srvs::srv::Trigger::Request> req,
             std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
        clear_map_handler(*req, *res);
      },
      rclcpp::ServicesQoS().keep_all());

  dynamic_sub_ = nh_->create_subscription<geometry_msgs::msg::TransformStamped>(
      "object_transform_updates", 10,
      std::bind(&ObjectMapTFServerROS::filtered_transform_callback, this,
                std::placeholders::_1));

  RCLCPP_DEBUG(nh_->get_logger(),
               "ObjectMapTFServerROS initialized. Static frame: %s",
               static_frame_.c_str());
}

void ObjectMapTFServerROS::run() {
  auto rate = rclcpp::Rate{rate_, nh_->get_clock()};
  while (rclcpp::ok()) {
    broadcast_transforms();
    rate.sleep();
  }
}

void ObjectMapTFServerROS::broadcast_transforms() {
  // One message for the whole map: every TF listener pays per message, and the
  // map only grows during a mission.
  auto transforms = std::vector<geometry_msgs::msg::TransformStamped>{};
  {
    auto lock = std::scoped_lock{mutex_};
    for (auto &entry : filters_) {
      for (const auto &filter_ptr : entry.second) {
        transforms.push_back(filter_ptr->getFilteredTransform());
      }
    }
  }
  if (!transforms.empty()) {
    tf_broadcaster_.sendTransform(transforms);
  }
}

bool ObjectMapTFServerROS::clear_map_handler(
    std_srvs::srv::Trigger::Request &req,
    std_srvs::srv::Trigger::Response &res) {
  auto lock = std::scoped_lock{mutex_};
  filters_.clear();

  res.success = true;
  res.message = "Cleared all object transforms and filters.";

  RCLCPP_INFO(nh_->get_logger(), "Cleared all object transforms and filters.");
  return true;
}

bool ObjectMapTFServerROS::set_transform_handler(
    auv_msgs::srv::SetObjectTransform::Request &req,
    auv_msgs::srv::SetObjectTransform::Response &res) {
  res.success = store_fixed_transform(req.transform);
  res.message = res.success ? "Stored transform for frame: " +
                                  req.transform.child_frame_id
                            : "Failed to capture transform";
  return res.success;
}

void ObjectMapTFServerROS::fixed_transform_callback(
    const geometry_msgs::msg::TransformStamped::ConstSharedPtr &msg) {
  if (!store_fixed_transform(*msg)) {
    RCLCPP_ERROR_STREAM(nh_->get_logger(), "Failed to store fixed transform: "
                                               << msg->child_frame_id);
  }
}

bool ObjectMapTFServerROS::store_fixed_transform(
    const geometry_msgs::msg::TransformStamped &transform) {
  const auto static_transform = transform_to_static_frame(transform);
  if (!static_transform.has_value()) {
    return false;
  }

  const auto target_frame = transform.child_frame_id;
  {
    auto lock = std::scoped_lock{mutex_};
    auto &filters = filters_[target_frame];
    filters.clear();
    filters.push_back(std::make_unique<ObjectPositionFilter>(
        *static_transform, 1.0 / rate_, nh_->get_clock()));
  }

  RCLCPP_DEBUG_STREAM(nh_->get_logger(), "Stored static transform from "
                                             << static_frame_ << " to "
                                             << target_frame);
  return true;
}

void ObjectMapTFServerROS::filtered_transform_callback(
    const geometry_msgs::msg::TransformStamped::ConstSharedPtr &msg) {
  auto lock = std::scoped_lock{mutex_};

  // Calculate actual dt
  static auto last_time = nh_->now();
  const auto current_time = nh_->now();
  const auto dt = (current_time - last_time).seconds();
  last_time = current_time;

  const auto object_frame = msg->child_frame_id;
  const auto static_transform = transform_to_static_frame(*msg);
  if (!static_transform.has_value()) {
    RCLCPP_ERROR(nh_->get_logger(), "Failed to capture transform");
    return;
  }

  auto it = filters_.find(object_frame);
  if (it == filters_.end()) {
    // Create first filter for this object
    filters_[object_frame].push_back(std::make_unique<ObjectPositionFilter>(
        *static_transform, 1.0 / rate_, nh_->get_clock()));
    RCLCPP_DEBUG_STREAM(nh_->get_logger(),
                        "Created new filter for " << object_frame);
    return;
  }

  bool filter_updated = false;
  const bool is_slalom_gate =
      object_frame.find("red_pipe_link") != std::string::npos ||
      object_frame.find("white_pipe_link") != std::string::npos;
  const bool is_bin_bottom =
      object_frame.find("bin_blood_link") != std::string::npos ||
      object_frame.find("bin_fire_link") != std::string::npos;

  // If object is a slalom gate or bin bottom, use a smaller distance threshold
  double current_distance_threshold_squared = distance_threshold_squared_;
  if (is_slalom_gate || is_bin_bottom) {
    current_distance_threshold_squared = 1.0;  // 1.0 metre'nin karesi
    RCLCPP_DEBUG_STREAM(
        nh_->get_logger(),
        "Using special distance threshold for object: " << object_frame);
  }

  // Find the closest filter to update
  double min_distance_squared = 1e9;
  ObjectPositionFilter *closest_filter_ptr = nullptr;

  // Calculate distance to each existing filter
  for (auto &filter_ptr : it->second) {
    const auto current = filter_ptr->getFilteredTransform();
    const auto d_position =
        std::array<double, 3>{current.transform.translation.x -
                                  static_transform->transform.translation.x,
                              current.transform.translation.y -
                                  static_transform->transform.translation.y,
                              current.transform.translation.z -
                                  static_transform->transform.translation.z};
    const auto distance_squared = std::inner_product(
        d_position.begin(), d_position.end(), d_position.begin(), 0.0);

    // Update closest filter
    if (distance_squared < min_distance_squared) {
      min_distance_squared = distance_squared;
      closest_filter_ptr = filter_ptr.get();
    }
  }

  if (closest_filter_ptr != nullptr &&
      min_distance_squared < current_distance_threshold_squared) {
    closest_filter_ptr->update(*static_transform, dt);
    filter_updated = true;
    RCLCPP_DEBUG_STREAM(nh_->get_logger(),
                        "Updated closest filter for " << object_frame);
  }

  // If no filter was updated, create a new one
  if (!filter_updated) {
    filters_[object_frame].push_back(std::make_unique<ObjectPositionFilter>(
        *static_transform, 1.0 / rate_, nh_->get_clock()));
    RCLCPP_DEBUG_STREAM(nh_->get_logger(),
                        "Created new filter for "
                            << object_frame << " due to distance threshold.");
  }

  // Update the frame IDs based on distance from the static frame
  update_filter_frame_index(object_frame);
}

void ObjectMapTFServerROS::update_filter_frame_index(
    const std::string &object_frame) {
  auto it = filters_.find(object_frame);
  if (it == filters_.end() || it->second.empty()) {
    return;
  }

  // Calculate distances from base_link to each filter's position
  std::vector<std::pair<size_t, double>> filter_distances;
  filter_distances.reserve(it->second.size());

  const std::string &base_link_frame = base_link_frame_;

  for (size_t i = 0; i < it->second.size(); ++i) {
    const auto &transform = it->second[i]->getFilteredTransform();

    // Create a point in the static frame at the filter's position
    geometry_msgs::msg::PointStamped point;
    point.header.frame_id = static_frame_;
    point.header.stamp = rclcpp::Time(0, 0, RCL_ROS_TIME);
    point.point.x = transform.transform.translation.x;
    point.point.y = transform.transform.translation.y;
    point.point.z = transform.transform.translation.z;

    // Try to transform point to base_link frame
    try {
      // Look up transform from static frame to base_link
      auto base_link_transform = tf_buffer_.lookupTransform(
          base_link_frame, static_frame_, tf2::TimePointZero,
          tf2::durationFromSec(1.0));

      // Transform the point to base_link frame
      geometry_msgs::msg::PointStamped point_in_base_link;
      tf2::doTransform(point, point_in_base_link, base_link_transform);

      // Calculate distance from base_link origin
      const double distance =
          std::sqrt(std::pow(point_in_base_link.point.x, 2) +
                    std::pow(point_in_base_link.point.y, 2) +
                    std::pow(point_in_base_link.point.z, 2));

      filter_distances.emplace_back(i, distance);
    } catch (tf2::TransformException &ex) {
      RCLCPP_WARN_STREAM(nh_->get_logger(),
                         "Transform lookup failed: " << ex.what());
      // Fallback: use distance from static frame instead
      const double distance =
          std::sqrt(std::pow(transform.transform.translation.x, 2) +
                    std::pow(transform.transform.translation.y, 2) +
                    std::pow(transform.transform.translation.z, 2));
      filter_distances.emplace_back(i, distance);
    }
  }

  // Sort filters by distance (closest first)
  std::sort(filter_distances.begin(), filter_distances.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });

  // Update frame IDs based on sorted distances
  for (size_t i = 0; i < filter_distances.size(); ++i) {
    auto &filter = it->second[filter_distances[i].first];
    auto transform = filter->getFilteredTransform();

    if (i == 0) {
      // Closest filter gets the base name without index
      transform.child_frame_id = object_frame;
    } else {
      // Other filters get indexed names (starting from 0)
      transform.child_frame_id = object_frame + "_" + std::to_string(i - 1);
    }

    // Update the filter with the new frame ID
    filter->updateFrameIndex(transform.child_frame_id);
  }
}

std::optional<geometry_msgs::msg::TransformStamped>
ObjectMapTFServerROS::transform_to_static_frame(
    const geometry_msgs::msg::TransformStamped transform) {
  const auto parent_frame = transform.header.frame_id;
  const auto target_frame = transform.child_frame_id;
  const auto static_to_parent_transform =
      get_transform(static_frame_, parent_frame, transform.header.stamp,
                    rclcpp::Duration::from_seconds(4.0));

  if (!static_to_parent_transform.has_value()) {
    RCLCPP_ERROR(nh_->get_logger(),
                 "Error occurred while looking up transform");
    return std::nullopt;
  }

  const auto parent_to_target_quaternion = tf2::Quaternion(
      transform.transform.rotation.x, transform.transform.rotation.y,
      transform.transform.rotation.z, transform.transform.rotation.w);

  auto parent_to_target_orientation =
      tf2::Matrix3x3{parent_to_target_quaternion};

  auto parent_to_target_translation = tf2::Vector3{
      transform.transform.translation.x, transform.transform.translation.y,
      transform.transform.translation.z};

  auto static_to_parent_quaternion = tf2::Quaternion{};
  tf2::fromMsg(static_to_parent_transform->transform.rotation,
               static_to_parent_quaternion);

  const auto static_to_parent_orientation =
      tf2::Matrix3x3{static_to_parent_quaternion};

  const auto static_to_parent_translation =
      tf2::Vector3{static_to_parent_transform->transform.translation.x,
                   static_to_parent_transform->transform.translation.y,
                   static_to_parent_transform->transform.translation.z};

  const auto static_to_target_orientation = tf2::Matrix3x3{
      static_to_parent_orientation * parent_to_target_orientation};

  const auto static_to_target_translation =
      tf2::Vector3{static_to_parent_translation +
                   static_to_parent_orientation * parent_to_target_translation};

  auto static_transform = geometry_msgs::msg::TransformStamped{};
  static_transform.header.stamp = nh_->now();
  static_transform.header.frame_id = static_frame_;
  static_transform.child_frame_id = target_frame;

  static_transform.transform.translation.x = static_to_target_translation.x();
  static_transform.transform.translation.y = static_to_target_translation.y();
  static_transform.transform.translation.z = static_to_target_translation.z();

  auto static_to_target_quaternion = tf2::Quaternion{};
  static_to_target_orientation.getRotation(static_to_target_quaternion);
  static_transform.transform.rotation = tf2::toMsg(static_to_target_quaternion);

  return static_transform;
}

std::optional<geometry_msgs::msg::TransformStamped>
ObjectMapTFServerROS::get_transform(const std::string &target_frame,
                                    const std::string &source_frame,
                                    const rclcpp::Time &lookup_time,
                                    const rclcpp::Duration timeout) {
  try {
    auto transform = tf_buffer_.lookupTransform(target_frame, source_frame,
                                                lookup_time, timeout);
    return transform;
  } catch (tf2::TransformException &ex) {
    RCLCPP_WARN_STREAM(nh_->get_logger(),
                       "Transform lookup failed: " << ex.what());
    return std::nullopt;
  }
}

}  // namespace auv_mapping
