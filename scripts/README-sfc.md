# Rendering on SF Compute

`scripts/sfc.py` runs vfbd3 on an H100 rented by the minute from
[SF Compute Autoresearch](https://autoresearch.sfcompute.com/docs), and brings the video back.

## Setup, once

1. Sign up at <https://autoresearch.sfcompute.com> and add credit on the
   [billing page](https://autoresearch.sfcompute.com/billing). New accounts start at $0, and nothing
   starts without credit.
2. Install the CLI and sign in. You need it only to mint the token below:

   ```sh
   curl -fsSL https://autoresearch.sfcompute.com/cli.sh | bash
   autor login
   ```

3. Mint a token for the script, with a spending cap (here $50 over 30 days), and keep it as `GMN_TOKEN`:

   ```sh
   autor api post /org/workspaces/vfbd3/tokens -d '{"ttl_hours": 720, "cap_usd": 50}'
   export GMN_TOKEN=gmnt_...
   ```

   If the token is bound to another workspace than its default, set `SFC_WORKSPACE` to the slug as well.
4. `pip install aiohttp yarl` on the machine that runs the script. Set `HF_TOKEN` too if you
   use the gated Flux or SD3 models.

## Use

```sh
scripts/sfc.py render frame in.mp4 out.mp4 --trial -- --prompt "murakami mural" --fast lightning
scripts/sfc.py render frame in.mp4 out.mp4 -- --prompt "murakami mural" --fast lightning --upscale 1080
scripts/sfc.py ui        # the same from http://127.0.0.1:8765/
```

`--trial` renders the first 2 seconds (`--trial 5` for 5, counted from `--start`) without `--upscale` to `out.trial.mp4`,
so you can judge the settings first. The live preview is written to `out.preview.jpg` as the run
goes. Open it in any viewer that reloads changed files, or use `ui`, which shows it on the page.

Ctrl-C once finishes the frame in progress and still downloads the video made so far. Twice
stops at once. Three times stops waiting, and the run carries on by itself. Rendering the same
output name again resumes where it stopped. `--detach` starts the run and returns; `attach out`
follows it later, and `fetch out` downloads a finished one.

## What it costs

A 1× H100 lists at $0.0594/min ($3.56/hr). Fridays are 33% off and weekends 20% off (US
Pacific). You pay from the moment the node is ready until it stops, and nothing while it waits
in the queue. The script stops the node when the run ends. If the script dies, the run stops
the node itself a minute after it ends, and an idle node stops on its own after 15 minutes
anyway (at most $0.89). A stopped node's disk keeps the models and the installed vfbd3. Disk
storage is free until 2027-01-12, and after that the first 250 GiB per organization stay free.
`scripts/sfc.py status` shows the node and its rate without waking it.

## How it works

One persistent node (`--node vfbd3`, on the `pytorch-2.13-cuda12.9` image) does all the work.
Each command goes through the HTTP API with the token:

- **Prepare.** Create or wake the node. Copy `sfc_node.py` onto it. Install vfbd3 at the commit
  `--ref` points to (default `main`) unless that commit is already installed.
- **Upload.** The input goes to `~/inputs/<hash>.mp4`, once per content hash, in 4 MiB parts, up
  to 256 MiB. Cut and shrink a bigger clip with ffmpeg first. A URL is downloaded by the node instead.
- **Run.** `vfbd3 <engine>` runs detached under `sfc_node.py run`, in `~/runs/<name>/`. The client
  polls `sfc_node.py peek` every few seconds for new log text, the frame count and a shrunken
  preview.
- **Collect.** The video is exported to a presigned link and downloaded. Then the node is
  stopped, unless another run on it is still going.

The HTTP API is the one Autoresearch labels *preview* (`/preview/...`). It may change until they
promote it to `/v1`, and if it does, `Client.call` and `Node` are the parts to update.
