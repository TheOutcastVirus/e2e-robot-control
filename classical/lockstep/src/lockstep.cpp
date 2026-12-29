// The team's auto-aim nodes, as they build them, in one process and on a
// clock that only moves when the simulator says so.
//
//   lockstep IMAGE_FILE COMPONENT_LIBRARY... --ros-args --params-file FILE
//
// Reads one Tick at a time from stdin, with the frame's detections behind it,
// and answers each with a Command on stdout; src/e2e_control/classical.py is
// the other end. Everything between two ticks happens in the same order every
// time, however fast the machine is, and no message leaves the process.
//
// The nodes keep time with ROS's clocks: now(), and wall timers, which count
// steady time. Both come from two functions in rcutils. This program defines
// its own, which the dynamic linker finds first, so no node has to change.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include <class_loader/class_loader.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/node_factory.hpp>
#include <rcutils/time.h>
#include <tr_messages/msg/ballistics_solution_estimations.hpp>
#include <tr_messages/msg/det_with_img.hpp>
#include <tr_messages/msg/embedded_robot_state.hpp>
#include <tr_messages/msg/embedded_user_input.hpp>
#include <tr_messages/msg/panels.hpp>
#include <tr_messages/msg/ref_data.hpp>
#include <tr_messages/msg/robot_estimations.hpp>
#include <tr_messages/msg/write_gimbal.hpp>
#include <tr_messages/srv/listen_serial.hpp>

namespace {
constexpr int64_t MS = 1000000;
constexpr int64_t EPOCH = 1000000000000; // ROS treats time zero as "not set"
constexpr uint32_t WIDTH = 1920, HEIGHT = 1200;
std::atomic<int64_t> clock_ns{EPOCH};
} // namespace

extern "C" rcutils_ret_t rcutils_steady_time_now(rcutils_time_point_value_t *now) {
    *now = clock_ns;
    return RCUTILS_RET_OK;
}
extern "C" rcutils_ret_t rcutils_system_time_now(rcutils_time_point_value_t *now) {
    *now = clock_ns;
    return RCUTILS_RET_OK;
}

namespace {

#pragma pack(push, 1)
struct Tick {
    int64_t time;                  // ns since the match began
    double position[3], quat[4];   // the lidar in the map; w first
    double yaw, pitch, yaw_rate, pitch_rate; // the gimbal's joints
    int32_t team;                  // RefData's colours
    int32_t hp;
    int64_t frame;                 // when the image was taken, or -1 without one
    int32_t detections;            // this many Detections follow
};
struct Detection {
    double x, y, width, height, score; // the box's centre and size, pixels
};
struct Command {
    int32_t valid;  // whether the state machine has commanded since the last tick
    int32_t shoot;
    double yaw, pitch; // joint angles
    // For analysis: the plates read since the last tick, the tracker's idea of
    // the infantry in the map (x, y, z, vx, vy, spin), and whether the ballistics
    // node solved for it.
    int32_t plates;
    int32_t tracked;
    double track[6];
};
#pragma pack(pop)

bool read_all(int fd, void *to, size_t size) {
    for (char *at = static_cast<char *>(to); size;) {
        const ssize_t got = read(fd, at, size);
        if (got <= 0)
            return false;
        at += got;
        size -= got;
    }
    return true;
}

void write_all(int fd, const void *from, size_t size) {
    for (const char *at = static_cast<const char *>(from); size;) {
        const ssize_t put = write(fd, at, size);
        if (put <= 0)
            throw std::runtime_error("the simulator has gone");
        at += put;
        size -= put;
    }
}

class Robot : public rclcpp::Node {
  public:
    Robot(const uint8_t *image, const rclcpp::NodeOptions &options) : Node("lockstep", options), image_(image) {
        using namespace tr_messages;
        const auto best = rclcpp::QoS(1).best_effort();
        odometry_ = create_publisher<nav_msgs::msg::Odometry>("/odin1/odometry_highfreq", best);
        state_ = create_publisher<msg::EmbeddedRobotState>("/embedded_robot_state", best);
        referee_ = create_publisher<msg::RefData>("/ref_data", best);
        user_ = create_publisher<msg::EmbeddedUserInput>("/embedded_user_input", best);
        detections_ = create_publisher<msg::DetWithImg>("yolox/det_with_img", best);
        service_ = create_service<srv::ListenSerial>(
            "read_robot_state", [this](const std::shared_ptr<srv::ListenSerial::Request>,
                                       std::shared_ptr<srv::ListenSerial::Response> response) {
                response->yaw = tick_.yaw, response->pitch = tick_.pitch;
                response->yaw_vel = tick_.yaw_rate, response->pitch_vel = tick_.pitch_rate;
                response->success = true;
            });
        gimbal_ = create_subscription<msg::WriteGimbal>("write_gimbal", best, [this](msg::WriteGimbal::SharedPtr m) {
            command_.valid = 1, command_.shoot = m->shoot, command_.yaw = m->yaw, command_.pitch = m->pitch;
        });
        plates_ = create_subscription<msg::Panels>("/panels", best, [this](msg::Panels::SharedPtr m) {
            command_.plates = m->panels.size();
        });
        solved_ = create_subscription<msg::BallisticsSolutionEstimations>(
            "/ballistics_solution_estimations", best,
            [this](msg::BallisticsSolutionEstimations::SharedPtr) { command_.tracked = 1; });
        track_ = create_subscription<msg::RobotEstimations>(
            "/robot_estimations", best, [this](msg::RobotEstimations::SharedPtr m) {
                const auto &p = m->infantry_estimation.pose.pose.position;
                const auto &v = m->infantry_estimation.twist.twist;
                const double track[] = {p.x, p.y, p.z, v.linear.x, v.linear.y, v.angular.z};
                std::memcpy(command_.track, track, sizeof track);
            });
    }

    void publish(const Tick &tick) {
        using namespace tr_messages;
        tick_ = tick;
        const rclcpp::Time stamp(EPOCH + tick.time);
        nav_msgs::msg::Odometry odometry;
        odometry.header.stamp = stamp, odometry.header.frame_id = "map";
        auto &pose = odometry.pose.pose;
        pose.position.x = tick.position[0], pose.position.y = tick.position[1], pose.position.z = tick.position[2];
        pose.orientation.w = tick.quat[0], pose.orientation.x = tick.quat[1];
        pose.orientation.y = tick.quat[2], pose.orientation.z = tick.quat[3];
        odometry_->publish(odometry);
        msg::EmbeddedRobotState state;
        state.header = odometry.header;
        state.yaw = tick.yaw, state.pitch = tick.pitch;
        state.yaw_vel = tick.yaw_rate, state.pitch_vel = tick.pitch_rate;
        state_->publish(state);
        msg::RefData referee;
        referee.header = odometry.header;
        referee.game_state = msg::RefData::GAME_STATUS_IN_COMPETITION;
        referee.team_color = tick.team, referee.robot_hp = tick.hp;
        referee_->publish(referee);
        msg::EmbeddedUserInput user;
        user.stamp = stamp, user.activate_cv = 1;
        user_->publish(user);
    }

    void show(const Tick &tick, const std::vector<Detection> &found) {
        using namespace tr_messages;
        auto frame = std::make_unique<msg::DetWithImg>();
        frame->image.header.stamp = rclcpp::Time(EPOCH + tick.frame);
        frame->image.width = WIDTH, frame->image.height = HEIGHT;
        frame->image.step = 3 * WIDTH, frame->image.encoding = "bgr8";
        frame->image.data.assign(image_, image_ + 3 * WIDTH * HEIGHT);
        frame->detection_info.header = frame->image.header;
        for (const Detection &one : found) {
            vision_msgs::msg::Detection2D out;
            out.header = frame->image.header;
            out.bbox.center.position.x = one.x, out.bbox.center.position.y = one.y;
            out.bbox.size_x = one.width, out.bbox.size_y = one.height;
            out.results.resize(1);
            out.results[0].hypothesis.class_id = "0", out.results[0].hypothesis.score = one.score;
            frame->detection_info.detections.push_back(out);
        }
        detections_->publish(std::move(frame));
    }

    Command take() {
        const Command out = command_;
        command_.valid = command_.plates = command_.tracked = 0;
        return out;
    }

  private:
    const uint8_t *image_;
    Tick tick_{};
    Command command_{};
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_;
    rclcpp::Publisher<tr_messages::msg::EmbeddedRobotState>::SharedPtr state_;
    rclcpp::Publisher<tr_messages::msg::RefData>::SharedPtr referee_;
    rclcpp::Publisher<tr_messages::msg::EmbeddedUserInput>::SharedPtr user_;
    rclcpp::Publisher<tr_messages::msg::DetWithImg>::SharedPtr detections_;
    rclcpp::Service<tr_messages::srv::ListenSerial>::SharedPtr service_;
    rclcpp::Subscription<tr_messages::msg::WriteGimbal>::SharedPtr gimbal_;
    rclcpp::Subscription<tr_messages::msg::Panels>::SharedPtr plates_;
    rclcpp::Subscription<tr_messages::msg::BallisticsSolutionEstimations>::SharedPtr solved_;
    rclcpp::Subscription<tr_messages::msg::RobotEstimations>::SharedPtr track_;
};

} // namespace

int main(int argc, char **argv) {
    // Whatever the nodes print goes to stderr; stdout carries only answers.
    const int out = dup(STDOUT_FILENO);
    dup2(STDERR_FILENO, STDOUT_FILENO);
    const std::vector<std::string> args = rclcpp::init_and_remove_ros_arguments(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: lockstep IMAGE_FILE COMPONENT_LIBRARY... --ros-args --params-file FILE\n");
        return 2;
    }
    const int file = open(args[1].c_str(), O_RDONLY);
    void *image = file < 0 ? MAP_FAILED : mmap(nullptr, 3 * WIDTH * HEIGHT, PROT_READ, MAP_SHARED, file, 0);
    if (image == MAP_FAILED) {
        std::perror(args[1].c_str());
        return 2;
    }

    const auto options = rclcpp::NodeOptions().use_intra_process_comms(true).start_parameter_services(false)
                             .start_parameter_event_publisher(false);
    rclcpp::executors::SingleThreadedExecutor executor;
    std::vector<std::unique_ptr<class_loader::ClassLoader>> loaders;
    std::vector<rclcpp_components::NodeInstanceWrapper> nodes;
    for (size_t i = 2; i < args.size(); i++) {
        loaders.push_back(std::make_unique<class_loader::ClassLoader>(args[i]));
        for (const auto &name : loaders.back()->getAvailableClasses<rclcpp_components::NodeFactory>()) {
            // Which of two timers due at once goes first is left to chance, so
            // no two nodes' ever are: the state machine, the last, is half a
            // millisecond behind the tracker.
            clock_ns += MS / 4;
            nodes.push_back(loaders.back()->createInstance<rclcpp_components::NodeFactory>(name)->create_node_instance(options));
            executor.add_node(nodes.back().get_node_base_interface());
        }
    }
    auto robot = std::make_shared<Robot>(static_cast<const uint8_t *>(image), options);
    executor.add_node(robot);
    const auto settle = [&] { executor.spin_all(std::chrono::seconds(10)); };
    settle();

    Tick tick;
    std::vector<Detection> found;
    while (read_all(STDIN_FILENO, &tick, sizeof tick)) {
        found.resize(tick.detections);
        if (!read_all(STDIN_FILENO, found.data(), found.size() * sizeof(Detection)))
            break;
        // What the robot reports comes first, then what it sees, then the timers
        // that are due now. A timer that is late runs once, so none may be late.
        const int64_t until = EPOCH + tick.time;
        while (clock_ns + MS / 4 < until) {
            clock_ns += MS / 4;
            settle();
        }
        if (clock_ns < until - 1)
            clock_ns = until - 1;
        robot->publish(tick);
        settle();
        if (tick.frame >= 0) {
            robot->show(tick, found);
            settle();
        }
        clock_ns = until;
        settle();
        const Command command = robot->take();
        write_all(out, &command, sizeof command);
    }
    for (auto &node : nodes)
        executor.remove_node(node.get_node_base_interface());
    executor.remove_node(robot);
    robot.reset();
    nodes.clear();
    rclcpp::shutdown();
    return 0;
}
