# Content pack for PickleClip

After a Modal job has written `shots.json` and `shot.npz`, export one pack per hit:

```
python pipeline/content_pack.py <job folder>
```

The job folder is either a clip-mode result or a hits-first job with `plan.json` and `w00`, `w01`, … windows.

Each hit folder contains:

| File | What it is |
|---|---|
| `vertical.mp4` | 1080×1920 crop of the source clip, zoomed on the hitter |
| `teach.mp4` | Teaching-look 3D reel of the same hit |
| `hd.mp4` | Studio HD reel (1080×1920, 60 fps), only when `GROUNDIES_HD=1` |
| `split.mp4` | Source crop stacked over the teaching reel |
| `caption.txt` | Suggested caption from the shot table, including confident mechanics labels |
| `shot.json` | Shot-table row. Paddle face angle is included only when the outline is a close-up |

`pack.json` lists the hits, captions, and a short voiceover line. The same folder is also written as `content-pack.zip`.

PickleClip can import that zip, add a voiceover, and post the clip. See the PickleClip README.
