
import cv2
import gym
import math
import rospy
import roslaunch
import time
import numpy as np

from cv_bridge import CvBridge, CvBridgeError
from gym import utils, spaces
from gym_gazebo.envs import gazebo_env
from geometry_msgs.msg import Twist
from std_srvs.srv import Empty

from sensor_msgs.msg import Image
from time import sleep

from gym.utils import seeding


class Gazebo_Linefollow_Env(gazebo_env.GazeboEnv):

    def __init__(self):
        # Launch the simulation with the given launchfile name
        LAUNCH_FILE = '/home/fizzer/enph353_gym-gazebo-noetic/gym_gazebo/envs/ros_ws/src/linefollow_ros/launch/linefollow_world.launch'
        gazebo_env.GazeboEnv.__init__(self, LAUNCH_FILE)
        self.vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self.pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self.reset_proxy = rospy.ServiceProxy('/gazebo/reset_world',
                                              Empty)

        self.action_space = spaces.Discrete(5)  # F,L,R, eL, eR
        self.reward_range = (-np.inf, np.inf)
        self.episode_history = []

        self._seed()

        self.bridge = CvBridge()
        self.timeout = 0  # Used to keep track of images with no line detected
        self.last_roi = None
        self.last_state = [0, 0, 1, 0, 0]

        self.image_data = None
        rospy.Subscriber('/pi_camera/image_raw', Image, self._image_callback)

    def _image_callback(self, data):
        self.image_data = data


    def process_image(self, data):
        '''
            @brief Coverts data into a opencv image and displays it
            @param data : Image data from ROS

            @retval (state, done)
        '''
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            print(e)

        # cv2.imshow("raw", cv_image)

        NUM_BINS = 3
        state = [0, 0, 0]
        done = False

        # Crop bottom part of image
        h, w, _ = cv_image.shape
        crop_height = int(h * 0.15)
        roi = cv_image[h-crop_height:h, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Convert to NumPy array for masking
        roi_np = np.array(roi)

        # Define color range for the line (BGR)
        lower = np.array([80, 110, 0])  # slightly lower to allow tolerance
        upper = np.array([120, 200, 255])  # slightly higher

        # Create mask for line color
        mask = cv2.inRange(hsv, lower, upper)

        # Find contours of the line
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        state = [0, 0, 0, 0, 0]
        done = False
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest_contour)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                self.timeout = 0

                # Divide width into 3 bins
                bin_width = w / 5
                if cx < bin_width:
                    state = [1, 0, 0, 0, 0]  # e-left
                elif cx < 2 * bin_width:
                    state = [0, 1, 0, 0, 0]  # left
                elif cx < 3 * bin_width:
                    state = [0, 0, 1, 0, 0]  # center 
                elif cx < 4 * bin_width:
                    state = [0, 0, 0, 1, 0]  # right                                               
                else:
                    state = [0, 0, 0, 0, 1]  # e-right

                self.last_state = state
               
                # Draw centroid on ROI for visualization
                cv2.circle(roi, (cx, cy), 5, (0, 0, 255), -1)  # red dot
                cv2.line(roi, (int(bin_width), 0), (int(bin_width), crop_height), (255,0,0), 2)
                cv2.line(roi, (int(2*bin_width), 0), (int(2*bin_width), crop_height), (255,0,0), 2)
                cv2.line(roi, (int(3*bin_width), 0), (int(3*bin_width), crop_height), (255,0,0), 2)
                cv2.line(roi, (int(4*bin_width), 0), (int(4*bin_width), crop_height), (255,0,0), 2)
        else:
            # No line detected
            self.timeout += 1
            if self.timeout > 4:
                done = True

        return self.last_state, done, roi

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, action):
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/unpause_physics service call failed")

        self.episode_history.append(action)

        vel_cmd = Twist()

        if action == 0:  # FORWARD
            vel_cmd.linear.x = 0.6
            vel_cmd.angular.z = 0.0
        elif action == 1:  # LEFT
            vel_cmd.linear.x = 0.3
            vel_cmd.angular.z = 0.5
        elif action == 2:  # RIGHT
            vel_cmd.linear.x = 0.3
            vel_cmd.angular.z = -0.5
        elif action == 3:  # eLEFT
            vel_cmd.linear.x = 0
            vel_cmd.angular.z = 1.0
        elif action == 4:  # eRIGHT
            vel_cmd.linear.x = 0
            vel_cmd.angular.z = -1.0

        self.vel_pub.publish(vel_cmd)

        while self.image_data is None:
            rospy.sleep(0.1)  # wait for first image only
        data = self.image_data

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            # resp_pause = pause.call()
            self.pause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/pause_physics service call failed")

        state, done, roi = self.process_image(data)
        self.last_roi = roi

        # Set the rewards for your action
        if not done:
            if action == 0:  # FORWARD
                reward = 4
            elif action == 1 or action == 2:  # LEFT or RIGHT
                reward = 5
            else:
                reward = 4 # eLEFT or eRIGHT
        else:
            reward = -50

        return state, reward, done, {}

    def reset(self):

        print("Episode history: {}".format(self.episode_history))
        self.episode_history = []
        print("Resetting simulation...")
        # Resets the state of the environment and returns an initial
        # observation.
        rospy.wait_for_service('/gazebo/reset_simulation')
        try:
            # reset_proxy.call()
            self.reset_proxy()
        except (rospy.ServiceException) as e:
            print ("/gazebo/reset_simulation service call failed")

        # Unpause simulation to make observation
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            # resp_pause = pause.call()
            self.unpause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/unpause_physics service call failed")

        # read image data
        while self.image_data is None:
            rospy.sleep(0.1)
        data = self.image_data

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            # resp_pause = pause.call()
            self.pause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/pause_physics service call failed")

        self.timeout = 0
        state, done, roi = self.process_image(data)
        self.last_roi = roi

        return state
