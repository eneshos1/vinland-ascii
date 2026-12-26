# Vinland ASCII

Turns a video into detailed colour ASCII, while the program's own source code scrolls
in a frosted glass panel in the corner.

![preview](preview.gif)

Every cell of the 366 x 120 grid is compared with the shapes of 32 characters such as
`& / ( ) = ? + ^ ' % $ # @`, and the best fit wins. The colour comes from the video.

## Run

```
pip install -r requirements.txt
python vinland_ascii.py clip.mp4
```

This plays the video in a window, without sound. `Esc` or `q` quits. Slow computers skip frames
to keep the speed right.

To save an MP4 with the original sound:

```
python vinland_ascii.py clip.mp4 -o ascii.mp4
```

Without a file name it plays `video.mp4` from this folder. Videos are not part of the repository.

Requires Python 3.9 or newer. ffmpeg comes with the `imageio-ffmpeg` package.

## Settings

At the top of `CodePanel` in `vinland_ascii.py`:

- `SPEED`: scroll speed of the code, in pixels per frame
- `GLASS`: brightness behind the code, from 0 (black) to 1
- `RADIUS`: how round the corners are

## Credits

- Font: [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (SIL OFL, see `fonts/OFL.txt`).
- Preview footage: *Vinland Saga*. All rights belong to its owners.
- Built with AI assistance (Claude).
