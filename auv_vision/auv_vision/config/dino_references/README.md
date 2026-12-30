# DINOv3 reference segmentation

Find an object in the camera image without training a model: paint it on a
few photos once, then every live frame is compared with that reference.

```
reference photos ──► dino_reference_gui.py ──► <object>.npz (this folder)
                       (paint the object)              │
camera image ──► dino_segmentation_node.py ◄───────────┘
                       │  ultralytics_ros/YoloResult (box + mask per region)
                       ▼
                camera_detection_node ──► object_transform_updates ──► mapping
```

## How it works

1. **DINOv3** splits the image into 16×16 px patches and gives each patch a
   feature vector. Patches that look alike get similar vectors.
2. **Reference:** the painted mask is shrunk to the patch grid. Patches mostly
   inside the paint are *object*, patches outside it are *background* (edge
   patches are skipped). Their dense features are saved, plus k-means
   prototypes of each set (32 object, 64 background). Areas marked as "not the
   object" (see `t` below) get 16 prototypes of their own, so a few marks are
   not lost among the background.
3. **Threshold:** each painted image is left out in turn and scored with the
   prototypes of the others; the threshold is the best split on those held-out
   patches. The saved `heldout_f1` is this honest score; `reference_f1` (scored
   on the painted images themselves) is always higher.
4. **Live:** for each patch of a frame,
   `score = best similarity to object prototypes − best similarity to background prototypes`.
   Patches above the threshold are the object. The score grid is upsampled to
   the image, cleaned, and every connected region becomes one detection with
   its own mask, published in the same message as the YOLO trackers.

Files: `scripts/dino/` (features, reference, matcher),
`scripts/dino_reference_gui.py`, `scripts/dino_segmentation_node.py`,
`launch/dino_segmentation.launch`.

## Setup (once)

```bash
pip install torch "transformers>=4.56"     # on the Orin: the CUDA torch that ultralytics already uses
```

The DINOv3 weights are gated: open
https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m, accept the
license, then `hf auth login` on the machine. The first run downloads ~90 MB
to `~/.cache/huggingface`. To run offline on the vehicle, copy that folder or
download the model to a directory and pass it with `--model` / `model:=`.

## 1. Make a reference

Photos: 4 images are enough for a large, distinct object, 6–8 for small or
similar-looking ones. Use different angles and distances, and at least one photo
from every camera and lighting you will run on: this matters more than the count.
Take them with `auv_bringup/save_images.launch` or with `--topic` below.

```bash
# from a folder of photos
ros2 run auv_vision dino_reference_gui.py --name torpedo_map --images ~/ref/torpedo_map

# or grab frames live from a camera (press g)
ros2 run auv_vision dino_reference_gui.py --name torpedo_map --images ~/ref/torpedo_map \
    --topic /taluy/cameras/cam_front/image_corrected
```

| Input | Action |
|---|---|
| left drag / right drag | paint / erase |
| `]` `[` | brush size |
| `n` `p` | next / previous image |
| `u` `c` | undo / clear |
| `t` | test mode: build the reference from what is painted, show the match on this image |
| left click (test mode) | mark a wrong region as "not the object" (blue); the test runs again |
| `s` | save the reference |
| `g` | grab a frame (`--topic`) |
| `q` | quit (masks are saved next to the images, so you can continue later) |

Masks are saved as `<image>_mask.png` (object) and `<image>_neg.png` (marked).

Tips: paint only the object; leave other props unpainted in some photos, they
become background. Then press `t` on photos you did not paint: if something
else lights up, click it. An image with only clicks is used for its marked
areas only, so the object may be in it unpainted. The reference is written to this folder (source tree) as
`<name>.npz`; commit it, then `colcon build` installs it.

Rebuild from the saved masks without a window, e.g. on the vehicle or after
changing the model:

```bash
ros2 run auv_vision dino_reference_gui.py --name torpedo_map --images ~/ref/torpedo_map --rebuild
```

## 2. Run it

```bash
ros2 launch auv_vision dino_segmentation.launch \
    objects:="['torpedo_map']" class_ids:="[4]" enabled:=true
```

| Topic / service | |
|---|---|
| `/yolo_result_dino_front` | `ultralytics_ros/YoloResult`: one detection + mono8 mask per region, `class_id` = the given id, mask `frame_id` = id |
| `/yolo_image_dino_front/compressed` | debug overlay |
| `/taluy/dino_segmentation_front/enable` | `std_srvs/SetBool`, like the YOLO trackers |
| `/taluy/dino_segmentation_front/enabled` | latched `std_msgs/Bool` |

Arguments: `camera` (name used in topics), `input_topic`, `objects` (reference
names), `class_ids` (one per object, the id used in `id_tf_map`), `rate`,
`threshold_offset` (+ stricter, − looser), `min_area_ratio` (smallest region as
a fraction of the image), `model`, `device`, `reference_dir`.

## 3. Connect it to mapping

Uncomment the `front_dino` camera in `config/detection_objects_<namespace>.yaml`.
`camera_detection_node` then reads `/yolo_result_dino_front` with
`front_camera_handler`, turns the DINO node on and off through
`enable_service`, and offers `vision/enable_front_dino_camera_detections`, so a
mission uses it like any camera:

```python
SetDetectionState(camera_name="front_dino", enable=True)
```

Any camera added to that yaml now gets its own `enable_<camera>_camera_detections`
service, and `enable_service:` names the detector node to switch with it.

## Tested

Real pool photos; photos used as a reference are never in the test. "Found" means
mask IoU above 0.3. For the other pool it means any detection on the board, and
for the pipes (box labels only) a mask covering over 30 % of the box.

| Object | Painted | Input | Result on unseen photos |
|---|---|---|---|
| Torpedo board | 4 | 448 px | found in 16 of 16, mean IoU 0.85, no false regions |
| Torpedo board, same reference in another pool | 4 | 448 px | found in 36 of 37 |
| Gate boards (tools and SOS, small) | 8 | 800 px | 92 % found, mean IoU 0.75 (448 px: 84 %, 0.58) |
| Octagon table | 6 | 640 px | found in 10 of 10, mean IoU 0.71 against boxes |
| Slalom pipes | 12 | 800 px | 30 % found, many false regions: use YOLO |

- Gate numbers are the average of 10 random choices of painted photos.
- In the other pool a white table was matched in 18 of the remaining 472 frames.
  One click on it in test mode removed all 18; the board was then found in 33 of
  37, and the lost ones show only a thin strip of it at the image edge.
- Without a painted photo from the round porthole camera, the torpedo board's
  mean IoU dropped to about 0.6, from 0.82-0.89 with one (640 px).
- The octagon reference also matched the torpedo board in the one test photo that
  showed it; no correction click was used there.
- Time per frame on an M2: about 42 ms at 448 px, 80 ms at 640, 145 ms at 800.

Other checks:

- Synthetic pool scenes from the sim textures (torpedo board target, gate board
  as distractor), reference from 3 painted images, 7 unseen images, DINOv3
  ViT-S/16 on an M2 (MPS): mean mask IoU 0.85, 40 ms/frame, held-out F1 0.80.

  One false region on a gate board, clicked in test mode (8 patches), raised
  DINOv3's IoU on the other 6 unseen images from 0.86 to 0.88, with no false
  regions left.
- ROS 2 Jazzy: node on CPU (~300 ms/frame in a 4-core VM), enable service and
  latched state, and through `camera_detection_node` + `front_camera_handler`
  to `torpedo_map_link` on `object_transform_updates`.

## Limits

- Resolution is one patch (16 px at 448 px input): edges are rough, very small
  objects (torpedo holes) need a bigger `--long-side`, which is slower. Objects
  thinner than a patch (slalom pipes) do not work well.
- The reference stores the model name; references must be remade if the model
  changes.
- It matches appearance, so two identical objects give two regions with the
  same class; the mapping separates them by distance as it does for YOLO.
