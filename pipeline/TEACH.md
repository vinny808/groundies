# Teaching-look hit reels

`teach_render.py` draws one Modal clip as a vertical 1080×1920 teaching reel.

It reads the SAM 3D Body mesh already saved in `shot.npz`. It does not find hits and it does not refit the body. When a paddle outline is present, the paddle pose comes from the existing `shotlib` fit.

The look:

- dark charcoal body with a white wireframe grid
- orange paddle and yellow ball
- net in front of the player
- dark navy background
- static low three-quarter camera facing the hitter
- yellow and white captions from `shots.json` when that file is there

```
python pipeline/teach_render.py <clip folder> [clip.mp4] [teach.mp4]
```

The clip folder is a hits-first window (`w00`, `w01`, …) or a clip-mode job folder, after `shot.npz` has been written. The breakdown video from `render.py` is unchanged.
