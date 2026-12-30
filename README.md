
# DroneCapture — Autonomous UAV Recovery

### Reinforcement Learning for Robotic-Assisted Drone Capture in Maritime Environments

![Isaac Lab](https://img.shields.io/badge/Framework-Isaac%20Lab-76B900?logo=nvidia&logoColor=white)
![Isaac Sim](https://img.shields.io/badge/Simulation-Isaac%20Sim-76B900)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![RL](https://img.shields.io/badge/Learning-PPO%20%7C%20MAPPO-blue)
![Status](https://img.shields.io/badge/Status-Active%20Research-orange)

## Overview

DroneCapture is a robotics research project investigating
autonomous aerial vehicle recovery using robotic manipulators
in challenging and dynamic maritime environments.

Built on NVIDIA Isaac Sim and Isaac Lab, the project explores
reinforcement learning as an approach to coordinating a
quadrotor and a robotic arm for autonomous mid-air capture
and recovery.

The primary application is autonomous drone recovery aboard
vessels supporting offshore wind farm inspection and
maintenance operations, where conventional landing approaches
may be limited by environmental disturbances and platform motion.

## Research Objectives

- Autonomous UAV navigation and robotic-assisted capture.
- Coordinated control of aerial and ground-based robotic systems.
- Robustness against wind, gusts and maritime platform motion.
- Single-agent and multi-agent reinforcement learning.
- Curriculum-based training for complex cooperative tasks.
- Collision avoidance and safety-aware control.
- Investigation of hardware-induced latency and its impact
  on autonomous robotic coordination.
- Preparation for future simulation-to-reality transfer.

## System Architecture

| Component | Description |
|---|---|
| Aerial vehicle | Custom quadrotor simulation, including Avular-inspired assets |
| Robotic manipulator | Universal Robots UR10 |
| Capture mechanism | Magnet-assisted capture |
| Simulation | NVIDIA Isaac Sim |
| Robotics framework | NVIDIA Isaac Lab |
| Learning framework | SKRL / PyTorch |
| Algorithms | PPO, MAPPO and experimental multi-agent approaches |
| Environmental disturbances | Wind, gusts and platform motion |

## Implemented Research Environments

### Single-Agent Reinforcement Learning

A centralized policy responsible for controlling both the
quadrotor and robotic manipulator.

The environment provides a baseline for studying coordinated
control, reward shaping, capture performance and robustness
under environmental disturbances.

### Multi-Agent Reinforcement Learning

A heterogeneous multi-agent architecture in which the UAV
and robotic manipulator are controlled by separate agents
working towards a shared capture objective.

This architecture investigates decentralized coordination,
cooperative learning and task-specific observation and
action spaces.

### Curriculum-Based Learning

Progressive training through increasingly complex scenarios,
including:

1. Static baseline tasks.
2. Independent agent training.
3. Moving target scenarios.
4. Environmental disturbances.
5. Cooperative capture.

### Safety-Aware Drone Capture

Ongoing development includes:

- Collision-aware reward and termination functions.
- Robotic arm collision avoidance.
- Physically consistent vehicle dynamics.
- Recovery behaviour.
- Robustness evaluation.
- Episode-level performance tracking.

## Repository Branches

This repository preserves multiple research iterations and
simulation configurations.

| Branch | Purpose |
|---|---|
| [`main`](https://github.com/StefanBanioi/Drones/tree/main) | Historical development baseline |
| [`Final-Single-Agent-Branch`](https://github.com/StefanBanioi/Drones/tree/Final-Single-Agent-Branch) | Earlier single-agent implementation |
| [`Drones-V2-for-Isaacsim5.1-and-isaaclab2.3.1`](https://github.com/StefanBanioi/Drones/tree/Drones-V2-for-Isaacsim5.1-and-isaaclab2.3.1) | Updated simulation framework and curriculum-based research |
| [`research/hardware-induced-latency`](https://github.com/StefanBanioi/Drones/tree/research/hardware-induced-latency) | Active research and experimental development |

> The branches represent different research stages and may
> require different versions of Isaac Sim and Isaac Lab.

## Research & Publications

### Bachelor's Thesis — Maastricht University

**Autonomous Drone Landing For Boat-Based Wind Farm
Maintenance: Utilizing Reinforcement Learning And
Robotic Arm-Assisted Capture At Sea**

BSc Data Science and Artificial Intelligence.

### Associated Research

**Curriculum-Based Adversarial Heterogeneous Agent RL
for Autonomous Quad-Copter Landing in Maritime Settings**

[View manuscript on OpenReview](https://openreview.net/forum?id=okUinZA3c3)

## Getting Started

Clone the repository:

​```bash
git clone https://github.com/StefanBanioi/Drones.git
cd Drones
​```

Select the active research branch:

​```bash
git checkout research/hardware-induced-latency
​```

Installation requirements depend on the selected research branch.

For the underlying simulation framework, refer to the official
documentation:

- [NVIDIA Isaac Lab](https://isaac-sim.github.io/IsaacLab/)
- [Isaac Lab Installation](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)
- [NVIDIA Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/)
- [SKRL](https://skrl.readthedocs.io/)

## Research Roadmap

- [x] Custom UAV and robotic manipulator environments
- [x] Single-agent reinforcement learning
- [x] Multi-agent reinforcement learning environments
- [x] Wind and environmental disturbance modelling
- [x] Curriculum-based training environments
- [x] Physics consistency improvements
- [x] Collision-aware capture environment
- [ ] Advanced safety and recovery mechanisms
- [ ] Systematic robustness and latency evaluation
- [ ] Simulation-to-reality validation
- [ ] Physical experimental deployment

## Author

**Stefan Banioi-Crijman**

- BSc Data Science & Artificial Intelligence — Maastricht University
- MSc Automotive Embedded Software — Politehnica University Timișoara

Research interests include autonomous robotics, reinforcement
learning, multi-agent systems, embedded systems and
simulation-based robotic control.

[GitHub](https://github.com/StefanBanioi)

## Acknowledgements

This repository is a research extension of
[NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab).

The original simulation framework, underlying robotics
infrastructure and associated contributions remain credited
to NVIDIA and the Isaac Lab community.

## License

The underlying Isaac Lab framework is distributed under the
[BSD-3-Clause License](LICENSE), with applicable components
distributed under the [Apache 2.0 License](LICENSE-mimic).

Third-party assets and dependencies remain subject to their
respective licenses.
