# Personal branch for the Hyundai Palisade and Kia Telluride with HDA II (2023-2025)

**This is one owner's personal branch of [sunnypilot](https://github.com/sunnypilot/sunnypilot). It is not an official sunnypilot branch. Use it at your own risk.**

It is made for the Hyundai Palisade and Kia Telluride with HDA II (2023-2025). HDA II is Highway Driving Assist 2. It is developed and tested on one car, a Palisade with a comma 3X. It started from the `pal23sp-hda2` port in [bryangerlach/openpilot](https://github.com/bryangerlach/openpilot).

## Use at your own risk

* You are the driver. Keep your hands on the wheel and your eyes on the road, and be ready to steer and to brake at all times.
* This branch changes without notice. A new version has been driven on one car at most before it appears here. There is no support and no warranty.
* With sunnypilot Longitudinal Control (Alpha) on, sunnypilot controls the gas and the brake in place of the car's own cruise. The car's own automatic emergency braking is then not active.
* No cruise controller in this branch is sure to stop for a standing car at highway speed. It can brake very late, or not at all.
* sunnypilot Longitudinal Control is marked Alpha. Take this word literally.

## Main features

The settings of this branch are in one panel: **Settings → Fork Features**. Each switch named below is there.

**First setup.** A device that is new to this branch gets a few settings once, after its first drive in a Palisade or Telluride with HDA II. They are set at the next restart of the device, so restart it once after the first drive:

* Radar Tracks set to **Full Radar**. sunnypilot then takes the cars ahead from the car's front radar. This also applies with the car's own cruise: there it changes when sunnypilot presses resume for you at a standstill, its forward collision warning, and the car ahead on the screen. sunnypilot then needs the radar's messages to engage. If it refuses to engage with a communication alert, set Radar Tracks to Off;
* the cruise controller **Stock+Model**. It drives only after you turn on sunnypilot Longitudinal Control (Alpha). This stays your own choice;
* the steering settings **Self-Tune**, **Enforce Torque Lateral Control**, the torque learner by speed and its matrix-based method.

The setup changes only settings that still have their default value. A device that already runs this branch is not touched by the update. You can change each of these settings back at any time. If you restore a settings backup on a freshly installed device, check these settings once afterwards.

* **The Palisade and the Telluride with HDA II.** sunnypilot steers the car. With sunnypilot Longitudinal Control (Alpha) it also controls the gas and the brake.
* **The car's front radar under sunnypilot Longitudinal Control.** The setting "Radar Tracks" has three values: Off, Lead Only and Full Radar. "Draw Radar Tracks" shows the tracks on the driving screen.
* **A choice of cruise controller** (the setting "Cruise Controller"):
  * *sunnypilot*: the normal sunnypilot cruise, unchanged.
  * *Stock Copy*: a copy of the car's own adaptive cruise. It uses the front radar and the car's camera, not the driving model.
  * *Stock+Model*: a copy of the car's own cruise drives, with this branch's tuning: gentler acceleration, earlier and softer braking, and other following distances. The driving model's own request counts in two cases: when its plan drops the speed by more than 5 mph (for example for slow traffic or a tight curve), and for stops (stop signs, red lights, queues). A smaller drop is ignored. The car coasts before such a slowdown. Stock+Model has two switches of its own:
    * *Start With the Car Ahead*: when the car ahead moves off, your car starts by itself, as the car's own cruise does. The driving model cannot refuse this start: be ready to brake when the car ahead leaves at a light that turns red, when it turns off, or when someone could cross. With the switch off, the driving model decides the start, which can take many seconds in slow traffic.
    * *Slow Down for Curves*: a small, gradual slowdown (at most 0.5 m/s²) before and into a curve that the car would take with more than 1.8 m/s² of sideways acceleration. It lets go while the car finishes the curve. It does not make a tight curve safe: slow down yourself.
* **Chill Mode** (a switch). It acts only with the cruise controller *sunnypilot*. sunnypilot then only follows the car ahead and holds the set speed, as before openpilot 1.0. It does not stop for red lights or stop signs. At a standstill it starts by itself when the car ahead leaves or is no longer detected, also at a red light. It does not slow down for curves (Smart Cruise Control still does, if it is on). Stay ready to brake.
* **Cars in the neighbor lanes on the instrument cluster.** With Stock Copy or Stock+Model, the cluster shows the boxes for the cars in the left and the right lane, as it does with the car's own cruise. They come from the front radar.
* **Cruise buttons like the car's own cruise.** The main button engages at once. The pause/resume button pauses, and resumes at the stored speed. Holding the speed stalk waits 1 s before each 5 mph step.
* **Steering that learns by speed.** "Speed-Dependent Self-Tune" learns separate torque parameters at different speeds. "Moment-Matrix Learner" learns them faster. "Friction Reduction" lowers the learned friction for a smoother steering feel.
* **Round gauges.** On the comma 3X, the switch "Round Gauges" shows the speed and the engine speed as round gauges on the driving screen.
* **The "Consider taking a break" alarm that does not end (Kia Telluride).** Two settings, "Break alarm: collision message" and "Break alarm: motion message to the camera", send the front camera two messages it misses under sunnypilot Longitudinal Control. With both off, the camera misses these messages, and the alarm can stay on. Automatic emergency braking stays off with them too.

Stock Copy and Stock+Model need sunnypilot Longitudinal Control (Alpha) and Radar Tracks set to Full Radar. Change these settings while the car is parked; a change applies at the next drive.

## Install

On the device, choose custom software and enter `installer.comma.ai/yufeng66/pal23sp-hda2`. The device builds the software at its first start, which takes several minutes.

---

The README of sunnypilot follows, unchanged.

![](https://user-images.githubusercontent.com/47793918/233812617-beab2e71-57b9-479e-8bff-c3931347ca40.png)

## 🌞 What is sunnypilot?
[sunnypilot](https://github.com/sunnyhaibin/sunnypilot) is a fork of comma.ai's openpilot, an open source driver assistance system. sunnypilot offers the user a unique driving experience for over 300+ supported car makes and models with modified behaviors of driving assist engagements. sunnypilot complies with comma.ai's safety rules as accurately as possible.

## 💭 Join our Community Forum
Join the official sunnypilot community forum to stay up to date with all the latest features and be a part of shaping the future of sunnypilot!
* https://community.sunnypilot.ai/

## Documentation
https://docs.sunnypilot.ai/ is your one stop shop for everything from features to installation to FAQ about the sunnypilot

## 🚘 Running on a dedicated device in a car
First, check out this list of items you'll need to [get started](https://community.sunnypilot.ai/t/getting-started-using-sunnypilot-in-your-supported-car/251).

## Installation
Next, refer to the sunnypilot community forum for [installation instructions](https://community.sunnypilot.ai/t/read-before-installing-sunnypilot/254), as well as a complete list of [Recommended Branch Installations](https://community.sunnypilot.ai/t/recommended-branch-installations/235).

## 🎆 Pull Requests
We welcome both pull requests and issues on GitHub. Bug fixes are encouraged.

Pull requests should be against the most current `master` branch.

## 📊 User Data

By default, sunnypilot uploads the driving data to comma servers. You can also access your data through [comma connect](https://connect.comma.ai/).

sunnypilot is open source software. The user is free to disable data collection if they wish to do so.

sunnypilot logs the road-facing camera, CAN, GPS, IMU, magnetometer, thermal sensors, crashes, and operating system logs.
The driver-facing camera and microphone are only logged if you explicitly opt-in in settings.

By using this software, you understand that use of this software or its related services will generate certain types of user data, which may be logged and stored at the sole discretion of comma. By accepting this agreement, you grant an irrevocable, perpetual, worldwide right to comma for the use of this data.

## Licensing

sunnypilot is released under the [MIT License](LICENSE). This repository includes original work as well as significant portions of code derived from [openpilot by comma.ai](https://github.com/commaai/openpilot), which is also released under the MIT license with additional disclaimers.

The original openpilot license notice, including comma.ai’s indemnification and alpha software disclaimer, is reproduced below as required:

> openpilot is released under the MIT license. Some parts of the software are released under other licenses as specified.
>
> Any user of this software shall indemnify and hold harmless Comma.ai, Inc. and its directors, officers, employees, agents, stockholders, affiliates, subcontractors and customers from and against all allegations, claims, actions, suits, demands, damages, liabilities, obligations, losses, settlements, judgments, costs and expenses (including without limitation attorneys’ fees and costs) which arise out of, relate to or result from any use of this software by user.
>
> **THIS IS ALPHA QUALITY SOFTWARE FOR RESEARCH PURPOSES ONLY. THIS IS NOT A PRODUCT.
> YOU ARE RESPONSIBLE FOR COMPLYING WITH LOCAL LAWS AND REGULATIONS.
> NO WARRANTY EXPRESSED OR IMPLIED.**

For full license terms, please see the [`LICENSE`](LICENSE) file.

## 💰 Support sunnypilot
If you find any of the features useful, consider becoming a [sponsor on GitHub](https://github.com/sponsors/sunnyhaibin) to support future feature development and improvements.


By becoming a sponsor, you will gain access to exclusive content, early access to new features, and the opportunity to directly influence the project's development.


<h3>GitHub Sponsor</h3>

<a href="https://github.com/sponsors/sunnyhaibin">
  <img src="https://user-images.githubusercontent.com/47793918/244135584-9800acbd-69fd-4b2b-bec9-e5fa2d85c817.png" alt="Become a Sponsor" width="300" style="max-width: 100%; height: auto;">
</a>
<br>

<h3>PayPal</h3>

<a href="https://paypal.me/sunnyhaibin0850" target="_blank">
<img src="https://www.paypalobjects.com/en_US/i/btn/btn_donateCC_LG.gif" alt="PayPal this" title="PayPal - The safer, easier way to pay online!" border="0" />
</a>
<br></br>

Your continuous love and support are greatly appreciated! Enjoy 🥰

<span>-</span> Jason, Founder of sunnypilot
