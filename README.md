# Two models, one server: our PhAIL 2026 simulation entry

**Write-up with rollout videos and charts: https://namgau.github.io/phail-open/**

[![Our final entry in the organisers' board run, 3x speed. Left: MolmoBot in MolmoSpaces houses. Right: pi0.5 in RoboLab.](docs/media/readme_hero.gif)](https://namgau.github.io/phail-open/#rollouts)

*Our final entry in the organisers' own board run, at 3× speed. Left: MolmoBot in MolmoSpaces houses. Right: pi0.5 in
RoboLab. More clips, with success and failure: [write-up, section 03](https://namgau.github.io/phail-open/#rollouts)
or the files in [docs/media/](docs/media/).*

Team IComeForFood. Final entry: submission `2efa325841920442`, MolmoSpaces 0.590, RoboLab 0.576, Total 0.583, 12th on
the board at the close. **Finalist:** in the finale the same image scored 0.505 in the organisers' final simulation run
on unpublished tasks and **31 of 53 (58.5%)** on the real Franka robot, then left in an earlier robot round.

**In one paragraph.** No single open model was good at both simulators, so one container serves two: MolmoBot-DROID for
MolmoSpaces houses and pi0.5-DROID for everything else. The first observation of an episode decides which. We
fine-tuned the action expert of MolmoBot and a LoRA of pi0.5 on one borrowed RTX 4090 and a few rented GPU hours. The
routing and the first fine-tune did the work. Every later round of fine-tuning and self-play stayed inside the noise,
and this page says what we measured and why we think that was.

## What you can reuse

1. **The router** ([serving/dual_policy.py](serving/dual_policy.py)): two models with different observation formats
   behind one positronic server, each with its own lock so that they run in parallel.
2. **A warning about the board**: the same image scored 0.550, 0.552 and 0.583. See [Noise](#noise).
3. **A RoboLab task generator** with a check against copying benchmark tasks ([data/rl_gen5.py](data/rl_gen5.py)).
4. **A scripted pick-and-place teacher for RoboLab** that reads simulator state and records clean joint targets
   ([data/expert_core.py](data/expert_core.py), [data/robolab_env_x.py](data/robolab_env_x.py)).
5. **Partial demonstrations**: cutting the successful part out of a failed multi-object episode and relabelling it
   ([data/partial_seg.py](data/partial_seg.py)).
6. **The negative results** [below](#what-did-not-work).

## Reproduce

```sh
docker build -f docker/Dockerfile -t phail-dual .
```

Then check it with `docker/test_policy_image.sh --gpu` from the
[positronic](https://github.com/Positronic-Robotics/positronic) repository and submit it as usual. The server needs
about 20 GB of GPU memory and takes up to 15 minutes to load from a cold disk.

### Is this the image we submitted?

**It is the same system, not the same bytes.** We are amateur students, and we learned a great deal from the other
teams during the competition: from their public images, repositories and Discord posts. Two files of the submitted
image, the router and a chunk-splicing module that our settings left switched off, were adapted from code in another
competitor's public Docker image, and a few helper functions in our MolmoBot server resembled another team's public
repository. Neither source had a licence, so we do not publish those files. For this release we wrote the serving code
again around a different design. Thank you to every team that shared its work: much of what we know, we learned from
you.

We checked the new code against the submitted one. Both models also load and answer in the new server on a 24 GB card.

| Check | Result |
|---|---|
| Route of 1,406 task texts and names × 3 start poses × 3 descriptors | 12,654 of 12,654 equal |
| MolmoBot server, same noise, 24 calls, including the pick-only rule (`tests/parity_molmobot.py`) | largest difference 0.0 |
| Whole server with stand-in models, 300 random episodes, both rules firing (`tests/parity_system.py`) | 7,500 of 7,500 calls identical |

The release has not been scored on the board, because the board closed before we wrote it. **Build check, 19 December
2026:** a clean build of this Dockerfile on a home PC finished without errors. The image unpacks to 41 GiB (44 GB), under the
grader's 55 GB limit, and contains both checkpoints. On 21 December the rebuilt image passed the official
image test and scored Total 0.548 on the board set; see [After the competition](#after-the-competition-21-december-2026).

### Where each part comes from

| Part | Source |
|---|---|
| Server, pi0.5 code | `positro/pi05-droid@sha256:9564a3f6…`, the organisers' image |
| MolmoBot code | [allenai/MolmoBot](https://github.com/allenai/MolmoBot) at `33c0ca77`, its locked environment, then torch 2.7.1+cu128 (the grader's GPU needs `sm_120` kernels) |
| MolmoBot weights | [allenai/MolmoBot-Img-DROID](https://huggingface.co/allenai/MolmoBot-Img-DROID), cast to bfloat16 |
| MolmoBot action expert | ours, [training/finetune_molmobot.sh](training/finetune_molmobot.sh) |
| pi0.5 weights | ours, [training/](training/README.md), from openpi's `pi05_droid_jointpos` |

The Dockerfile copies the last four from our public submission image, so it builds without any training.

## Method

![The loop we ran: generate tasks, collect demonstrations, fine-tune, decide on a held-out test, confirm on the board](docs/media/readme_loop.png)

![The serving system: a router sends house tasks to MolmoBot-DROID and everything else to pi0.5-DROID, both on one 24 GB GPU slice](docs/media/readme_system.png)

### Routing

| Episode | Model | How it is recognised |
|---|---|---|
| MolmoSpaces house | MolmoBot | the task uses the wording MolmoBot was trained on, and the arm does not start in a lab or RoboLab pose |
| MolmoSpaces lab scene, RoboLab, real robot | pi0.5 | everything else |

Why two models, measured by us on the same episodes:

| Set | pi0.5 | MolmoBot |
|---|---|---|
| 82 MolmoSpaces pick episodes | 20 | **70** |
| 55 MolmoSpaces lab-scene tasks on the board | **29** | 8 |

We first routed on the rig descriptor that the grader sends. In early December it became empty, every episode silently
went to pi0.5, and it took us four days and several submissions to notice. **Log the first observation of every
session, and never let a missing field pick a model silently.**

### MolmoBot for houses

- **Fine-tune of the action expert only**: 1,500 steps, batch 64, learning rate 1e-4, 60% demonstrations from
  MolmoSpaces' scripted planner in houses outside the benchmark, 40% MolmoBot-Data. On 45 episodes in held-out houses:
  **28/45 against 17/45** for the released weights.
- **Playing each chunk 1.2 times faster.** Nearly all our house failures were timeouts. On the 320-episode public
  benchmark: 0.631 against 0.609, one run each, so treat it as a hint.
- **A push for stuck doors.** On "close the …", MolmoBot often reaches the door and stops. If the hand stays still, the
  server sends a short straight push. **37/80 against 25/80** in our simulator runs.
- **Pick first.** If the arm is still with an open gripper for 2.5 s on a pick-and-place task, the model gets only
  "pick up the X" until the gripper closes. Not measured on its own.

### pi0.5 for the rest

LoRA on the language model, full training of the action expert, frozen image encoder, 224×224 images, joint deltas.

| Round | Data | Our test set |
|---|---|---|
| v3, from the released weights, 6,000 steps, batch 32 | 14,900 MolmoBot-Data episodes + 300 real DROID episodes | 23/54 |
| v4, from v3, 4,000 steps, batch 16 | more of the same | 16/39, stopped early |
| average of v3 and v4 | – | **24/54** |
| r1, from v3 | v4 data + 44 successful self-play episodes | 21/54 |
| r1b | more steps and more self-play | 14/54, and 22/54 averaged with its start |
| r2 | self-play that also covers harder task kinds | 23/54, and 23/54 averaged |
| r3, from the v3/v4 average, 1,000 steps (submitted) | 70% v4 data, 30% of the 247 episodes below | 21/54, and 21/54 averaged |

The test set is 27 generated RoboLab-style tasks, two episodes each, never trained on. On a second set close to the
failing kinds (16 tasks, two episodes each) the v3/v4 average and r3 both solved 6 of 32.

The 247 episodes of r3: 137 successes and 110 cut-out parts of failures. 55 of them came from the scripted teacher.

**Regrasp prompt.** pi0.5 sometimes hovers over the object with an open gripper. The server then says "pick up the X"
for six calls. In our first test the rule fired in 1 of 45 episodes. We loosened its limits, but never showed that it
helps.

## Results

![Board Total of every stage-2 submission over the season: a climb, a break when the router failed, then a plateau inside the noise](docs/media/readme_season.png)

![Success of the final entry by task set and skill in the organisers' board run](docs/media/readme_skills.png)

![Finale: board Total and final simulation score against real-robot success for the 14 finalists](docs/media/readme_finale.png)

### Noise

Board scores of our last images, without the ones that had routing bugs. Total is the mean of the two halves; each half
pools 50 + 55 tasks.

| Image | Change | MolmoSpaces | RoboLab | Total |
|---|---|---|---|---|
| mb21 | pi0.5 v3, released MolmoBot | 0.590 | 0.600 | 0.595 |
| mb25 | start-pose routing, fine-tuned MolmoBot expert | 0.600 | 0.519 | 0.560 |
| mb29t | separate locks, MolmoBot 1.2× | 0.581, 0.610, 0.619 | 0.532, 0.499, 0.468 | 0.557, 0.554, 0.544 |
| mb29p | pi0.5 average of v3 and v4 | 0.581 | 0.499 | 0.540 |
| mb31b | pi0.5 round r2 | 0.638, 0.552 | 0.485, 0.517 | 0.562, 0.535 |
| **mb32f** | pi0.5 round r3 | 0.562, 0.562, 0.590 | 0.542, 0.538, **0.576** | 0.552, 0.550, **0.583** |

The same image moves by about ±0.03 in Total, and one of the four task groups once moved by 0.16. **No image in this
table is measurably better than another.** Our final 0.583 is the best of three draws, not a better policy.

### What did not work

| Tried | Result |
|---|---|
| Serving tricks on stock pi0.5: shorter chunks, asking early, lower-case prompts, the other camera | all below stock: 28/102 stock, 23/102 with 8-step chunks, 21/102 when asking early |
| Real-time chunking around stock pi0.5 | 39/105 RoboLab tasks on the board, the same as without |
| pi0.5 played faster | v3 at 1.2×: 23/54, the same. The v3/v4 average at 1.2× and 1.35×: 19/54 and 21/54, against 24/54 |
| More demonstrations of the same kind (v4) | no gain alone, a tie when averaged with v3 |
| Self-play rounds r1 to r3 | 14 to 23 of 54, never above v3 and v4 averaged |
| Averaging three or four checkpoints | 20/54 and 23/54 |
| Keeping MolmoBot's gripper closed once it holds something | broke pick-and-place: it never let go |
| A second MolmoBot fine-tune, and its average with the first | 0.591 and 0.609 on the 320-episode benchmark, against 0.609 |

### Why we think self-play stalled

- **It only teaches what already works.** Successful self-play episodes come from tasks the model can do. About 20 of
  the 50 RoboLab `stage_2` tasks failed in almost every submission: sorting by attribute, thin objects into mugs, left
  of / right of, taking things out. Self-play gave us almost no examples of those.
- **The scripted teacher could have.** It reads object poses, so it solves tasks the model cannot. It came in the last
  three days and gave 55 episodes. We would now write it first.
- **The failures are grasps.** In 62 failed picks of stock pi0.5 that we sorted by script, 43 closed the
  gripper and held nothing. No change to chunk timing can fix that.

## After the competition (21 December 2026)

The organisers gave us credits for two checks, run after the write-up was submitted. The version sent as our entry is the git tag `entry-2012`.

**The rebuilt image scores like the submitted one.** Built from this repository, pushed as
`docker.io/namgau/phail_open@sha256:ea6a3c0acc41ed1a1dc1bbe4e7949e4704e94747592898fa9d2b2edadb456535`, passed the official
image test, then ran on the 210-episode board set:

| Image | MolmoSpaces | RoboLab | Total |
|---|---|---|---|
| Rebuilt from this repository | 0.600 | 0.496 | **0.548** |
| Submitted image, three earlier runs | 0.562 / 0.562 / 0.590 | 0.542 / 0.538 / 0.576 | 0.552 / 0.550 / 0.583 |

**Real robot: 23 of 47** on the 12 held-out finale tasks (4 each, random clutter, 120 s), against 30 of 48 on the same
tasks in the finale. The organisers left one episode out for a wrong setup; their corrected report keeps
23 successes. The 95% intervals (35%–63% and 48%–75%) overlap; pooled, 53 of 95 (about 56%).
The operator stopped 13 of the 47 counted episodes because the arm moved an unrelated object.

![Real-robot re-run, successes, 3x speed](docs/media/readme_robot.gif)

## Limits

- We chose images and settings using public simulator tasks and the board itself. Scores on unseen tasks may be lower.
- The RoboLab task generator uses object types that also appear in the benchmark, in our own scenes and wording. It
  drops a task whose wording or exact set of target objects matches a benchmark task.
- The small comparisons above (45 to 105 episodes) cannot separate differences below roughly 15 points.
- The scripts in `training/` and `data/` are the ones we ran, with paths and names cleaned up. They were not run again
  after that cleaning, apart from their self-checks.

## Files

| Folder | Content |
|---|---|
| `serving/` | what runs in the container: `dual_policy.py` (router), `molmobot_server.py`, `rules.py` |
| `docker/` | the build |
| `training/` | pi0.5 LoRA, checkpoint averaging, MolmoBot expert fine-tune |
| `data/` | task generator, scripted teacher, conversion to LeRobot, partial demonstrations |
| `tests/` | comparison with the submitted image |

Licence: Apache-2.0. Third-party terms are in [NOTICE](NOTICE).
