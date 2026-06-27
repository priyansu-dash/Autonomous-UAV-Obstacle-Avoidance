# Activate the conda environment drone_env

# Step 1: source the miniconda

source /home/pd-2407/miniconda3/bin/activate

# Step 2: conda activate drone_env

conda activate drone_env

# Run it in three steps:

# Step 1: Start the simulation (in the first terminal)

cd path/to/Autonomous-UAV-Obstacle-Avoidance

./launch_sim.sh

# Step 2: To monitor the drone run in a second terminal:

gz sim -g  

# Step 3: Run the Python mission script (in the second terminal)

cd path/to/Autonomous-UAV-Obstacle-Avoidance

python3 fly_mission.py

# Step 4: Kill the simulation (in the first terminal)

Press Ctrl+C in the first terminal to stop the simulation

# To clean up the PX4 waste logs and memory 

# Step 0: Use the bash script to clean the simulation

cd path/to/Autonomous-UAV-Obstacle-Avoidance

./clean_px4.sh

**To do it manually** 

# Step 1: Nuke the Build Artifacts

cd ~/PX4-Autopilot  # Adjust this path if your PX4 is located elsewhere
make clean

# If make clean doesn't clear enough, you can aggressively remove the whole build folder:

rm -rf build/*

# Step 2: Clear the Compiler Cache (ccache)

Bash

ccache -C

You can also check how much space it was taking before deleting it by running ccache -s.
# Step 3: Delete Accumulated Flight Logs (ULog files)

Every time you spawn the drone in Gazebo, PX4 records a .ulg log file. Over weeks of testing your obstacle avoidance and RRT* algorithms, these logs quietly eat up gigabytes of space.

To wipe all previous simulation logs, run this inside the PX4-Autopilot directory:
Bash

rm -rf build/px4_sitl_default/rootfs/log/*

(If you used the aggressive rm -rf build/* in Step 1, these logs are already gone!)
# Step 4: Purge ROS 2 Logs

Since you are using ROS 2 for your mission logic, ROS has likely been silently saving logs for every single node crash, topic echo, and simulation run. These hide in a hidden .ros folder in your home directory.

Clear them out with:
Bash

rm -rf ~/.ros/log/*