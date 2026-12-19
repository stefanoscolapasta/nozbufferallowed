---
layout: post
title: "How I got 3D Gaussian Splatting down to ten seconds"
last_modified_at: 2026-12-19
excerpt: "I wanted 26 dB in 100 seconds on a 4080. Somewhere between a very broken monkey and a few million splats, I changed my mind about what was slow."
---
{% assign art = '/assets/training-3dgs' | relative_url %}
<link rel="stylesheet" href="{{ art }}/post.css">

*Updated December 19, 2026*

Back in July I got to the end of a very long paragraph explaining why I wasn't going to bother optimizing my radix sort, and wrote this in parentheses.

> Ideally I'd like to reach 26db in 100 seconds on a 16gb 4080 card, but I dont shy away from the fact that I'm sure this can be somehow achieved in 10 seconds, I know it can...

The very next line was less confident.

> Currently it takes me not less than 3-5 minutes though.

I'm quite happy I didn't delete that bit. Also, we need to talk about the radix sort.

<figure class="gs-figure">
  <video controls playsinline muted preload="none" poster="{{ art }}/stump-poster.webp" width="960" height="600" aria-label="Stump training in real time, followed by an orbit around the trained splats">
    <source src="{{ art }}/stump.mp4" type="video/mp4">
    <a href="{{ art }}/stump.mp4">Watch Stump train in real time</a>
  </video>
  <figcaption>Stump, RTX 4090. The first 10.15 seconds are the training loop at 1× speed. The orbit afterwards is rendered from the finished model. It took 13.90 seconds from opening the prepared scene to having the model. <a href="https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/assets/project-page/ultrafast-runs.json">Run details</a>.</figcaption>
</figure>

That's [PERF-GS](https://github.com/electronicarts/perf-gs). Across the nine [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) scenes the published Ultrafast preset averages **10.51 seconds at 27.13 dB on a 4090**. On the 4080 I was talking about in July it's **17.62 seconds**, also at 27.13 dB. The clock starts with the images, cameras and initial splats ready and stops when the GPU finishes training. I'll get back to what that leaves out, and to the slightly embarrassing lengths I went to for those last 510 milliseconds.

<nav class="gs-jumps" aria-label="Jump to a section">
  <a href="#the-last-few-tiles">Nsight captures</a> · <a href="#how-many-steps-am-i-going-to-do-this-for">Densification</a> · <a href="#how-much-memory-does-a-splat-take">VRAM</a> · <a href="#so-did-i-write-the-fastest-trainer">Benchmarks</a>
</nav>

## Well, it was meant to be a monkey

The idea is to take a bunch of photos of a scene and be able to move a camera through it, including to places where I never took a photo.

I came at this backwards. I work in rendering, and at EA I'd spent a good chunk of time optimizing the *forward* pass of Gaussian splatting. You give me a few million splats and a camera and I have to get you an image in a few milliseconds. Very reasonable thing to spend your time on if you want to ship something with splats.

At some point I started playing with [Gigi](https://github.com/electronicarts/gigi) (thank you Alan, I love that thing), heard about Slang and decided to write a little 2D Gaussian trainer. I was going through [TinyDiffRast](https://github.com/JJBannister/tinydiffrast) at the time. If you're a graphics programmer and the whole differentiable rendering thing hasn't quite clicked, give the *Rasterize Then Splat* part a go.

I wanted to be able to put a breakpoint somewhere between “this pixel is too blue” and “move this Gaussian a little to the left”. Writing the whole thing in Slang, with Python recording the work through SlangPy, seemed like a good way of forcing myself to understand what went on in between.

Anyhow, here's May 3rd.

<figure class="gs-figure">
  <div class="gs-triptych">
    <a href="{{ art }}/suzanne-0.png"><img src="{{ art }}/suzanne-0.png" alt="The initial sparse grey points outlining Suzanne"><span>Step 0</span></a>
    <a href="{{ art }}/suzanne-3000.png"><img src="{{ art }}/suzanne-3000.png" alt="A blue cloud with long spikes in place of the monkey"><span>Step 3,000</span></a>
    <a href="{{ art }}/suzanne-fixed.png"><img src="{{ art }}/suzanne-fixed.png" alt="Recognizable blue monkey head after the projection fix"><span>3,000, fixed</span></a>
  </div>
  <figcaption>Camera 0, same 1,980 starting points, same seed. The last two are from separate runs on either side of a projection fix. Click any image for the full frame.</figcaption>
</figure>

I had twenty renders of Blender's Suzanne, all twenty of which I was quite happily training on. No test set. No densification. The idea was to see if I could overfit a monkey.

At step 10,000 the [log](https://github.com/electronicarts/perf-gs/tree/66b4267/outputs/train/suzanne_10k) read 829 seconds, previews and all. The final report gave me 33.15 dB, computed from the mean squared error in linear RGB across those same twenty training views.

[This is what 33.15 dB looked like.]({{ art }}/suzanne-10000.png) About 59% of the pixels in the target images are pure black. I was doing an *excellent* job of reconstructing black.

This is why, for the rest of this post, I'll be quite pedantic about which images we're measuring. Take every eighth camera out, never train on it, and at the end put the camera back and render it. PSNR is a logarithmic way of expressing how far off the photograph we are. Higher is better. Compute it **per image** and then average. Taking the log after averaging the squared errors gives you a different number. [Guess how I know.](https://github.com/electronicarts/perf-gs/commit/0afae58)

## Who gets to write the gradient?

A splat is a little 3D ellipsoid with a position, rotation, scale, opacity and some color information. Project it and you get a fuzzy ellipse. For each image tile I make a list of the ellipses touching it, sorted front to back. A thread owns a pixel, walks its list and blends.

Say the first splat covers 80% of my pixel. The next one covers half of what's left. Its color contributes 10% to the image. There's still 10% left for whatever's behind it.

Now I compare the image with the photo, get a loss, and work out how much changing each parameter would change that loss. The color derivative for the second splat is lovely. Multiply the incoming color gradient by 0.1. The opacity derivative is a little more annoying. Making that splat more opaque also hides some of whatever was behind it. I also had a separate loss on the image alpha and managed to get [its derivative wrong](https://github.com/electronicarts/perf-gs/commit/079bc3b) along the way.

Once I've summed those contributions, Adam uses the gradient and its recent history to update the parameters. Pick another camera, render again, repeat. That's a training step. For 3,000 of them to fit in ten seconds, the budget is **3.33 ms per step**, including all the housekeeping. That's about a fifth of a 60 Hz frame, and I have to differentiate the bloody thing too.

The interesting bit, GPU-wise, is what happens when I have my answer. Where do I put it?

In [my first backward shader](https://github.com/electronicarts/perf-gs/blob/66b4267/shaders/rasterize/tile_binned/backward.slang) the answer was pretty much this.

```text
one thread per pixel
    for every splat my pixel visited
        work out my contribution to its gradient
        atomicAdd that to the splat's gradient
```

That's three components for position, three for scale, four for the quaternion, one for opacity and three for color. **Fourteen atomic adds**. Per entry I visited. Per pixel.

If a splat covers a whole 16×16 tile, that's up to 3,584 read-modify-writes going to the same fourteen addresses, just from this tile. The GPU's pretty good at adding numbers. I've also asked it to make sure 256 threads can update the same numbers without losing anybody's contribution.

I wrote in the first draft that accumulating in groupshared memory wouldn't make a difference. My [May 5th commit message](https://github.com/electronicarts/perf-gs/commit/b79e284) says I got a 1.7× improvement on the backward pass doing just that. Apparently I should read my own commit messages.

But why am I making all these threads agree on a sum in the first place?

```text
one lane per splat in this tile
    sum = 0
    for every contributing pixel
        sum += my contribution from this pixel
    atomicAdd the sum to my splat's gradient
```

Now the sum lives in registers. I still have to deal with the same splat appearing in other tiles. Within the tile, though, adding one more pixel costs me arithmetic instead of another trip to the shared gradient buffer.

There's a fairly obvious problem with this code. I'm splat number 67. How on earth do I know how much of the pixel is left for me?

## Splat number 67

The transmittance reaching me is the product of `(1 − alpha)` for every splat in front of me at this pixel. Replaying 66 splats to find that out would be silly. Replaying them again for number 68 would be particularly silly.

I borrowed the idea of checkpointing from [Taming 3DGS](https://arxiv.org/abs/2406.15643). During the forward pass, at the start of every group of 32 entries in the tile list, save the accumulated RGB and transmittance for each pixel. Four half floats, eight bytes. Call those 32 entries a *bucket*.

Counting from one, my bucket starts at 65. I load its checkpoint. Lanes 0 and 1 have computed the opacities of 65 and 66. I need their two factors multiplied together. Lane 3 needs those two and mine. That's an exclusive prefix product, which we can do across a warp. The nice bit is that I only need the dot product of the color in front with the incoming RGB gradient, so I can scan a single extra number per pixel. The [current shader](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/rasterize/tile_binned/backward_persplat.slang) combines the two scans and works on two pixels at a time so the GPU can make progress on one chain while the other waits.

This is a trade I quite like. Spend some bandwidth in the forward pass, keep a bunch of values alive in registers in the backward pass, and get rid of an absurd number of contended writes. Of course, I now have to **pay** for those registers. Each SM (streaming multiprocessor) has a finite register file. Make every thread hang on to too many values and fewer warps can be resident. Push it far enough and the compiler may spill some of them to memory.

It was tempting to start shaving variables off the shader. Then I had a look at the end of the dispatch.

## The last few tiles

<figure class="gs-figure">
  <a href="{{ art }}/nsight-20.png"><img class="gs-wide" src="{{ art }}/nsight-20.png" loading="lazy" width="780" height="520" alt="A pink bonsai on a woven purple cloth, with a pale wall behind it"></a>
  <figcaption>Bonsai, iteration 1,560. This is the actual frame stored inside the July 20th Nsight Graphics capture.</figcaption>
</figure>

Look at the wall on the left. Now look at the flowers. If I give one thread group to each tile, what are the chances those two groups finish anywhere near each other?

The first version gave eight warps to a 16×16 tile. They'd process eight buckets, then another eight, and so on. Towards the end of the dispatch most of the GPU had run out of work and a few groups were still ploughing through their lists.

So I made one more list. For each tile, find the furthest entry any pixel actually reached before it became opaque enough to stop. Round up to whole buckets, prefix sum the counts and spit out the live `(tile, bucket)` pairs. Now I can launch **one warp per live bucket**. The eight warps in a group can be doing work for completely different tiles.

That also meant I could drop 8 KiB of groupshared floats and another KiB of pixel counts per group. The lanes in a warp want the same pixel at the same time, so I let them read it directly through the texture cache. I kept the shared staging for the checkpoints. [Here's the change.](https://github.com/electronicarts/perf-gs/commit/68a5d7f)

<figure class="gs-figure gs-compare">
  <fieldset>
    <legend>Nsight Graphics · Bonsai · RTX 3090</legend>
    <input type="radio" name="bonsai" id="gs-before" checked><label for="gs-before">July 17 · Per tile</label>
    <input type="radio" name="bonsai" id="gs-after"><label for="gs-after">July 20 · Flat buckets</label>
    <div class="gs-images gs-trace">
      <a href="{{ art }}/nsight-tile.png"><img src="{{ art }}/nsight-tile.png" width="1036" height="652" loading="lazy" alt="Per tile. SM throughput falls away before the backward dispatch finishes. Warp occupancy is under half for most of the pass."></a>
      <a href="{{ art }}/nsight-flat.png"><img src="{{ art }}/nsight-flat.png" width="1036" height="652" loading="lazy" alt="Flat buckets. SM throughput stays high for longer, with more resident warps."></a>
    </div>
  </fieldset>
  <figcaption>Switch between the two captures. Watch the right end of the purple SM throughput curve and the orange warp occupancy row below it. Each screenshot is zoomed to its own backward range, so compare the shapes here and the times below. Click through for the time ruler.</figcaption>
</figure>

I froze training at step 1,560, seed 42, Vulkan, clocks locked to base. The two captures used the same settings, though the reconstructions differ slightly. The screenshots show a frame apiece. These are the medians across 59 and 64 captured frames respectively.

| Bonsai, RTX 3090 | Per tile | Flat buckets |
| :--- | ---: | ---: |
| Raster backward | 6.85 ms | 6.13 ms |
| Whole GPU frame | 16.47 ms | 15.71 ms |
| SM throughput | 71.5% | 81.8% |
| Active compute warps | 39.8% | 69.8% |
| Register file allocated | 60.9% | 80.2% |
| DRAM throughput | 10.1% | 9.9% |

The counters cover the raster backward range, including projection backward and, in the second version, 0.042 ms to build the live list. [Capture data]({{ art }}/nsight-bonsai.csv) · [Original traces and exports](https://github.com/electronicarts/perf-gs/tree/68a5d7f/nsight/gpu_trace/out)

I love the register row. The faster version has **more** of the register file allocated. That's the share occupied by resident compute work. You can't read the compiler's register count per thread off that row. We got a lot more warps onto the machine and kept the SMs busy longer. The [throughput counters](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-system-architecture.html) are relative to each unit's own sustained peak. There's no sign here of running out of external memory bandwidth.

Scroll back to the start of that same July 17th frame, though, and there's a little 0.57 ms pass called `clear_grads`. **7.2% SM throughput. 90.5% DRAM throughput.** All that bandwidth to write zeroes.

I'll come back to those zeroes.

## How many steps am I going to do this for?

While I was messing around with the backward pass I was also trying to figure out why I had to run it 30,000 times.

Consider a splat sitting across two spokes of a bicycle wheel and the bit of background in between. Moving it to the left helps one spoke. Moving it to the right helps the other. Averaged over the footprint, the position gradient can be beautifully close to zero. Congratulations, we've converged to a blurry wheel.

At some point you need more primitives. This is *densification*. The [original 3DGS](https://arxiv.org/abs/2308.04079) algorithm looks at how hard the optimizer is trying to move the splat on screen. Above a threshold, clone a small one or split a large one. Quite an ingenious way of getting a signal almost for free. But if I decide I need more detail, why is the answer always *one more splat*? And in which direction?

What I liked about [SAD-GS](https://vcai.mpi-inf.mpg.de/projects/SAD-GS/) was that we already have a pretty good description of what's missing. It's in the photograph.

Take a little patch of the image. Compute the image gradient at each pixel and average the outer products of those gradients. That's a 2×2 structure tensor. The nice thing about squaring the directional change is that the light-to-dark edge of a spoke and the dark-to-light edge on the other side **reinforce** each other. Project the three axes of the Gaussian into this patch and you can ask how much detail each axis is trying to cover. I'd much rather split *across* the spokes than along them.

Accumulate that evidence over several views and one parent can turn into a little grid of children, with a different number along each axis. You can put a lot of detail in the right place early, while there are still plenty of steps left to optimize it. That was the appeal of the 3,000-step schedule in the paper. Cutting the budget by a factor of ten leaves very little time to fix a bad guess.

This got me very excited, so naturally I implemented it wrong.

Take one axis of a Gaussian with standard deviation σ. Split it in two, make each child half as wide and put their centers at ±σ/4. Sounds fairly reasonable, right?

The variance of that equal-weight mixture is the variance *inside* the children plus the variance of their centers. That's σ²/4 + σ²/16, or **5/16 of what I started with**. I'd just thrown away most of the spread along the very axis I wanted to cover.

<figure class="gs-figure">
  <a href="{{ art }}/split.svg"><img class="gs-plot" src="{{ art }}/split.svg" width="640" height="236" loading="lazy" alt="The first split piles both children near the center. Wider spacing restores the variance of the parent."></a>
  <figcaption>Dashed line, the parent. Solid line, the equal-weight mixture. The ticks are the child centers. Matching the variance still leaves us with a different shape.</figcaption>
</figure>

Put the centers at ±(√3/2)σ instead and the two terms add up to σ². That's where the slightly mysterious `sqrt(12)` in the [spacing code](https://github.com/electronicarts/perf-gs/blob/fa3701b/shaders/densify/split_anisotropic.slang) comes from. Imagine paying for thousands of gradient updates to grow back something you keep shrinking every time you split.

The [July 13th commit](https://github.com/electronicarts/perf-gs/commit/fa3701b) says 23.5 to 24.15 dB. I changed other settings in there too, so I can't tell you how much of that was the spacing. I can tell you exactly how much variance I was missing :)

The other end of this problem is fairly obvious once you've asked for a 2×2×2 split. That one decision just gave you seven extra splats to project, sort and optimize on every subsequent step. Suppose there's room for three. Which three of the eight children do you keep?

In the [current implementation](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/densify/rank_families.slang) I can split along the strongest axis first, then the next, and stop at a complete 2×2×1 family. Four children, three extra slots. Competing proposals are ranked by gradient per child. During growth I do the structure-aware pass every 500 steps, with cheaper gradient-based splits and clones in between at 100-step intervals. In Ultrafast, growth ends at step 1,600. That leaves 1,400 updates to settle the result.

By [July 23rd](https://github.com/electronicarts/perf-gs/blob/8fe1a20/README.md) I had a 3,000-step run across all nine scenes averaging **72.6 seconds and 26.61 dB** on the 3090. By [August 7th](https://github.com/electronicarts/perf-gs/blob/5be861b/README.md) that was **47.2 seconds and 26.60 dB**. Both used quarter resolution even indoors, and SH0, a single color per splat. Among other things, I'd [shrunk the tiles from 16×16 to 8×8](https://github.com/electronicarts/perf-gs/commit/280645b).

Smaller tiles make more lists and can duplicate a splat into more of them. But a tiny ellipse touching a corner now gets tested against at most 64 pixels in that tile instead of 256. And those eight-byte checkpoints? One bucket's worth of them just went from 2 KiB to 512 bytes.

## Would I still flatten the buckets?

While putting this post together I went back and timed the three backward implementations that are still in the repo. I took the 1,593,548 splats from the Stump video above, froze a forward pass and fed the **same image gradient** to all three.

The first view has 16,224 tiles. The median tile has 222 splats in its list. The longest has 1,922. So, surely the flat version wins?

| Stump view · RTX 4090 | Per pixel | Per splat, tiled | Flat buckets |
| :--- | ---: | ---: | ---: |
| 0 | 11.275 ms | **1.439 ms** | 1.544 ms |
| 40 | 11.147 ms | **1.449 ms** | 1.546 ms |
| 80 | 8.897 ms | **1.221 ms** | 1.275 ms |

Nope.

Transposing the work is still a huge win. Even the current per-pixel reference, which already reduces gradients in a tile, takes 7.3–7.8× as long as the tiled per-splat path. But flattening the buckets **cost** 4.5–7.3% here. The two per-splat paths produced identical values in all fourteen decoded gradient arrays.

On view 0 the difference is 105 microseconds. Building the list takes 24 of those. Blaming the extra pass would be very convenient and would leave me with another 81 microseconds to explain.

The GPU, scene, shader and tile size have all changed since July. With only 64 pixels to share, reusing the tile's data is a much cheaper proposition. I'd want to vary tile size on the same GPU and model to isolate that effect. I wouldn't pick the default kernel for a whole training run from three views of a finished model.

<details class="gs-notes">
  <summary>How I timed the replay, with the raw samples</summary>
  <p>Vulkan GPU timestamps around <code>rasterize_backward</code>, including projection and, where applicable, list compaction. No Adam, gradient clear or forward time in the interval. I replayed 1,245 × 825 views at SH0, with all pixels active and the Mip filter off so all three paths could do the same job. These are diagnostic settings. The video uses the full Ultrafast recipe.</p>
  <p>Per camera and variant I discarded 12 warm-ups and took the median of 36 measurements, cycling through all six orders. Relative L2 error against the per-pixel gradient stayed below 0.054%. The <a href="{{ art }}/replay.json">summary</a> includes the model digest and tile counts. Here's the <a href="{{ art }}/replay.csv">raw CSV</a> and the <a href="{{ art }}/replay.py" download>replay script</a> for <a href="https://github.com/electronicarts/perf-gs/tree/fa6cf3e">this checkout</a>. Run it from the repo root with <code>--ply</code> pointing at an exported Stump model. The exact video snapshot isn't bundled.</p>
</details>

## What if I only did a quarter of the backward pass?

It's quite easy to come up with a way of making a trainer much faster if you don't particularly care about the image that comes out of it.

One thing I did want to keep was the full forward image. I use SSIM as part of the loss, and its estimate of local contrast, amongst other things, comes from an 11×11 neighborhood. I'd like the neighboring pixels to be there even if I only intend to backpropagate through a few of them.

So, render the image. Compute the loss. Keep a quarter of the image gradients, multiply those by four, zero the others. Now the important bit. **Don't run the same loop over 64 pixels and multiply by zero 48 times.** Give the backward pass a compact list of the selected pixels.

I used [spatiotemporal blue noise](https://arxiv.org/abs/2112.09629) to spread the samples out. The little detail I like is that the mask advances every time I come back to *that camera*. If I train on the kitchen sink, leave to go look at the fridge for a while and come back, I want the next slice for the sink.

<figure class="gs-figure">
  <a href="{{ art }}/sampling.svg"><img class="gs-plot" src="{{ art }}/sampling.svg" width="640" height="293" loading="lazy" alt="Reducing the supervised fraction from 100% to 25% saves 7.5 seconds. Going to 10% saves only another 1.1 seconds and loses 0.443 dB."></a>
  <figcaption><a href="https://github.com/electronicarts/perf-gs/blob/04e2efa/docs/stbn_pixel_sampling.md#measured-results">Early 3090 sweep</a>, nine scenes at quarter resolution, 3,000 steps, seed 42. This version picked a fixed count per tile. The <a href="https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/stbn_pixel_sampling.md">shipped mask</a> takes a quarter of each slice, so the count varies across tiles.</figcaption>
</figure>

From 100% to 25% I saved 7.5 seconds, going from 40.4 to 32.9. Asking for 10% (six pixels per tile) bought me another 1.1 seconds and cost 0.44 dB. At some point you run out of backward pass to optimize.

Which brings me to the 4080.

## The fastest way I found to clear a buffer

In October I took a [GPU timestamp profile of Bicycle](https://github.com/electronicarts/perf-gs/blob/20bccb4/docs/performance_bottlenecks_20261008.md). Fixed camera at step 1,560, about 1.64 million live splats in 3 million slots, 10% of the pixels, 48 repeats with the learning rates zeroed. I'd turned on third-degree spherical harmonics (SH3), so a splat could now change color depending on which way you looked at it.

Updating the extra color coefficients with Adam took **1.24 ms**. Radix sort took **1.15 ms**. The entire raster backward, projection included, took **0.93 ms**.

Remember those zeroes? There were six buffers holding the intermediate gradients of the projected splats. In that profile I cleared 144 MB in 0.20 ms. In the later build with room for 7 million splats, six buffers at eight bytes per entry came to **336 MB** per step. About a terabyte of perfectly good zeroes over 3,000 steps.

The last consumer of those gradients is the shader that takes them back into 3D. It already knows which slot it's working on. So I had it reset the slot after reading it. The dedicated clear went away. Projection backward got a little slower. Fair enough.

SSIM was even more satisfying. I'd left two great big loops over 11×11 windows in there. The Gaussian kernel is separable. Run eleven taps horizontally, then eleven vertically, and share the neighborhood in the thread group. The gradient ended up closer to the double-precision reference too.

Here's a [separate Nsight comparison](https://github.com/electronicarts/perf-gs/blob/04e2efa/README.md#per-step-overhead) at Bicycle step 560, clocks locked to base. This is what those changes were worth together with two more fixes.

| GPU time, selected passes | Before | After |
| :--- | ---: | ---: |
| Clear gradient buffers | 0.48 ms | — |
| Projection backward | 0.22 ms | 0.27 ms |
| SSIM | 1.65 ms | 0.29 ms |
| Radix sort | 1.58 ms | 1.24 ms |
| Densification bookkeeping | 0.25 ms | 0.07 ms |
| **Whole step** | **10.50 ms** | **8.07 ms** |

Bookkeeping could ignore invisible splats and stop altogether once growth was over. On a complete SH0 Bicycle run this batch of changes took **34.8 seconds down to 27.5**, at 24.42 and 24.44 dB respectively. Still on the older resolution settings.

## About that radix sort

When a projected Gaussian lands on screen, how many tiles should I put it in?

Take a very thin diagonal ellipse and draw a square around it. A whole bunch of tiles in the corners will never see the thing. Worse, if the opacity is low enough, even some pixels *inside* your usual three-sigma cutoff won't contribute. For a peak opacity *o* and a cutoff of 1/255, the radius in standard deviations is `sqrt(2 log(255 o))`, provided the peak clears the cutoff. At full opacity that's 3.33. At 0.01 it's only 1.37.

[Speedy-Splat's SnugBox and AccuTile](https://arxiv.org/abs/2412.00578) give you tighter bounds and a way to walk the tile rows the ellipse actually intersects. Each false positive I avoid is one fewer pair to emit, sort and then visit. I had that part early on.

What I hadn't appreciated was how many times I was sorting the **same depth**.

In the old implementation a splat touching twenty tiles would generate twenty 64-bit keys, each one a tile ID plus a depth. First, a small win. That October view of Bicycle had 15,965 tiles. How many of the high sixteen bits of the tile ID ever change? Exactly. On [3,278,310 identical input pairs](https://github.com/electronicarts/perf-gs/blob/20bccb4/docs/performance_bottlenecks_20261008.md#3-stop-sorting-constant-key-bits--measured-low-risk-opportunity), six byte passes instead of eight took 0.956 ms down to 0.737 ms. Identical output, down to the last bit.

Then the much nicer observation. If I'm going to use the depth of the splat's center everywhere anyway, I can sort my **splats** by depth once, emit the pairs in that order, and do a **stable** sort of the pairs by tile alone.

```text
front to back         A        B        C
tiles touched         2, 5     2        5

emit                  2A  5A  2B  5C
stable sort by tile   2A  2B  5A  5C
```

A still comes before B in tile 2 and before C in tile 5. No depth in the pair key. I can also give each pair its own thread, so the guy unfortunate enough to get a splat covering half the screen doesn't hold up his entire warp emitting pairs.

<figure class="gs-figure">
  <a href="{{ art }}/room.svg"><img class="gs-plot" src="{{ art }}/room.svg" width="640" height="291" loading="lazy" alt="Room's GPU step dropped from 12.99 to 8.74 ms. Binning and sorting dropped from 3.98 to 1.44 ms, the largest saving."></a>
  <figcaption><a href="https://github.com/electronicarts/perf-gs/blob/04e2efa/README.md#rasterizer-and-binning">Fixed Room model</a>, RTX 4080, 950k splats, SH3, resident targets, no growth or Mip filter. Other passes include loss, projection backward and Adam.</figcaption>
</figure>

Binning and sorting account for **2.54 of the 4.25 ms** we got back here. So much for my July paragraph.

The rest is worth mentioning too. Invert the 2×2 covariance and evaluate the opacity sigmoid once per splat. Have a lane blend two pixels so they can share a record load. And before evaluating 45 extra SH coefficients, check if the splat made it into *any* tile. In that October Bicycle view, 69% hadn't. The [isolated SH pass](https://github.com/electronicarts/perf-gs/blob/20bccb4/docs/performance_bottlenecks_20261008.md#4-sh-forward-evaluates-invisible-splats--measured-straightforward) went from 0.559 to 0.189 ms with identical visible records.

Don't blindly do that last one in Adam, by the way. A zero gradient today doesn't mean yesterday's momentum is gone.

Across all nine scenes, the [whole batch of rasterizer, binning, shading and split changes](https://github.com/electronicarts/perf-gs/blob/04e2efa/README.md#rasterizer-and-binning) brought the SH3 loop from **45.4 to 31.0 seconds**, at 26.89 and 26.96 dB. By then I was training indoors at half resolution. This is why I haven't drawn one continuous line from the monkey to ten seconds. I'd have to change what the axes mean halfway down the page.

## How much memory does a splat take?

I used to answer this by adding up the size of its parameters. Very optimistic.

SH3 adds fifteen coefficients per color channel. That's 45 floats. Adam keeps two more numbers per parameter, a running estimate of the gradient and one of its square. Just the two extra moment arrays, at ten million slots, are **45 × 2 × 4 × 10,000,000 = 3.6 GB**. That's before I've stored a single coefficient, let alone drawn anything.

In October I had a configuration that [asked for 16.97 GiB](https://github.com/electronicarts/perf-gs/blob/20bccb4/docs/performance_bottlenecks_20261008.md) on a 16 GiB 4080. Before the viewer. A scene could have fewer than two million live splats and I'd still have paid for the capacity of ten million. That's a rather different problem from the bandwidth I was wasting clearing gradients. It also made me very suspicious of some multi-second pauses I'd seen during growth, although I don't have a page-fault trace to prove it.

I ended up attacking this from three directions.

**Keep less history per parameter.** Store the moments in BF16, keep the parameters in FP32. There's a catch. If every update to a running average is smaller than half a representable step, rounding to nearest can keep giving you the same number forever. [Stochastic rounding](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/common/adam_precision.slang) occasionally rounds the other way, with a probability proportional to the bit you'd have thrown away. In the [old SH3 sweep](https://github.com/electronicarts/perf-gs/blob/04e2efa/README.md#optimizer-precision), average VRAM across thirteen scenes went from 9.20 to 7.53 GiB and time from 27.4 to 25.4 seconds. The nine-scene Mip-NeRF 360 score rounded to 26.96 dB both ways.

**Stop optimizing splats that barely show up.** I can accumulate how much of the image each splat actually contributed, including the transmittance in front of it. A big opaque splat behind a wall can have a very impressive opacity and a contribution of zero. Prune early enough and I save work on every remaining iteration.

Here's [one November experiment](https://github.com/electronicarts/perf-gs/blob/04e2efa/docs/pareto_results.csv) on Bicycle, 3,000 steps, SH0, one seed on the 4080. Each row keeps the previous change.

| Bicycle | Final splats | Loop | Test PSNR |
| :--- | ---: | ---: | ---: |
| No pruning | 5.50M | 22.36 s | 24.499 dB |
| Prune at end of growth | 3.61M | 19.40 s | 24.519 dB |
| Start at step 1,000 | 3.22M | 17.04 s | 24.510 dB |
| Add BF16 moments | 3.25M | 16.50 s | 24.505 dB |

I'd love to stop the table there. On Room, that first pruning change took the three-seed mean from 30.364 down to 30.105 dB. The threshold has quite an opinion about which scene you're training.

**Be picky about what lives on the GPU.** Bicycle has 169 training photos. Caching them costs 656 MiB, plus 1,311 MiB for their structure maps before padding. Balanced streams the photos from system RAM into a reusable texture. Ultrafast keeps them and the maps resident. That's how the preset with *fewer* splats ends up using *more* VRAM.

I even tried [caching 63 of the photos](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/benchmarks.md#where-memory-goes). It avoided 1,120 uploads in 3,000 steps. The loop went from 17.00 to 16.65 seconds, averaging two runs each. I'd happily take the 350 ms. On a small card I'd quite happily give them back.

The transfer that annoyed me most was four bytes. Every ten steps the viewer wanted a snapshot and the CPU read back one GPU counter to find out how many splats to copy. The CPU had to wait for the answer. Adding just that readback to an [isolated fixed-step test](https://github.com/electronicarts/perf-gs/blob/20bccb4/docs/performance_bottlenecks_20261008.md) took 5.45 ms to 5.69 ms per step. The actual training loop records forward, loss, backward and Adam in one GPU submission. I'd gone to some trouble to keep the CPU out of the way, and here I was getting it involved again for a number in the viewer.

## It would help if the photos agreed with each other

Say I photograph the same bit of wall twice. In one photo it's in the middle of the frame. In the other it's in the corner and a little darker. What's my optimizer supposed to do with that?

One option is to spend some of those lovely, expensive SH coefficients learning that the wall changes color. Another is to [fit one number for the lens](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/mipnerf360_3k.md#adapting-the-falloff-to-other-cameras). COLMAP already tells me which points correspond across photos. Compare how their brightness changes as they move away from the image center, and estimate the strength of the falloff.

The [Truck experiment](https://github.com/electronicarts/perf-gs/blob/c28a801/docs/camera_falloff_results.csv) took 121 ms to fit that number. At 3,000 steps I got 26.18 dB with a flat response, 26.02 with a fixed cos⁴ falloff, and **27.26 with the fitted one**. On Dr Johnson the fixed version cost me nearly four dB. The fit decided to pretty much leave the images alone.

I also started using stereo matches between training photos to fill some holes in the sparse starting point cloud. In [one nine-scene 4080 comparison](https://github.com/electronicarts/perf-gs/blob/c28a801/README.md#mip-nerf-360-at-3000-steps) at seed 1, stereo and the earlier fixed lens model together took the tuned recipe from 27.18 to 27.74 dB. Setup plus training went from 36.74 to 40.67 seconds. I was quite happy to spend those four seconds.

## So, did I write the fastest trainer?

Of the open-source trainers I actually ran on the same **RTX 4080**, yes. I think the interesting comparison here is Quality. I can give the optimizer a little longer, beat the other four configurations on average held-out PSNR and still finish well before the next one.

| Nine scenes · RTX 4080 | Loop | PSNR | End VRAM |
| :--- | ---: | ---: | ---: |
| PERF-GS Ultrafast | **17.62 s** | 27.13 dB | 5.29 GiB |
| PERF-GS Balanced | 25.97 s | 27.39 dB | **2.80 GiB** |
| **PERF-GS Quality** | **32.44 s** | **27.90 dB** | 4.80 GiB |
| LiteGS, aggressive 1M | 59.27 s | 27.58 dB | — |
| SAD-GS, host cache | 159.21 s | 27.19 dB | — |
| SkipGS, FastGS Standard | 184.26 s | 27.43 dB | — |
| FastGS-Big | 325.86 s | 27.83 dB | — |

These are the November [same-card measurements](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/benchmarks.md#rtx-4080-comparison). The gap to LiteGS is 1.83×. The gap to FastGS-Big is 10.04×. On the seven-scene subset FastGS-Big actually edges out Quality, 29.44 to 29.40 dB. Flowers and Treehill count.

A few details matter. PERF-GS ran on Windows using Vulkan, the others on CUDA under WSL2. The 16 GiB budget hurt SAD-GS on Bicycle. The trainers have different initializers, schedules and renderers. This compares the recipes I could run on this card. It doesn't tell you how fast Vulkan is relative to CUDA.

And if what you want is a file you can load in a viewer, the 4080 Ultrafast number is **31.28 seconds from process launch to a synced PLY**. That's starting from a prepared COLMAP scene. If you hand me a folder of unposed JPEGs, we have some more work to do.

<details class="gs-notes">
  <summary>Exactly what went into the comparison</summary>
  <p>One headless run per scene and configuration, seed 42, all nine Mip-NeRF 360 scenes. Quarter resolution outdoors and half indoors. Every eighth camera in filename order was held out, 246 photos in total. Each method rendered its own views. Graphdeco RGB8 PSNR was averaged over views within each scene, then equally over scenes. I used these scenes to tune the presets.</p>
  <p>Loop time includes the final GPU sync. Loading, initialization, evaluation and export are outside it. Memory is process-local GPU usage sampled at loop end. Peak usage can be higher. Dashes indicate missing comparable measurements. Ultrafast and Balanced use 3,000 steps with SH2. Quality uses 3,500 with SH3, a larger growth budget and a final pruning pass.</p>
  <p><a href="https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/mipnerf360_3k.md">Protocol and commands</a> · <a href="https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/data/NVIDIA_GeForce_RTX_4080_presets.csv">PERF-GS</a> · <a href="https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/data/mipnerf360_litegs_4080.csv">LiteGS</a> · <a href="https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/data/mipnerf360_peers_4080.csv">Other trainers</a> · <a href="https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/data/NVIDIA_GeForce_RTX_4090_presets_current.csv">Separate 4090 sweep</a></p>
</details>

## About those last 510 milliseconds

I could have picked Stump on the 4090, quoted the 7.86-second headless run and gone to bed.

Unfortunately I'd written *ten seconds* and I wanted the average to start with a nine.

There are two November 22nd sweeps in my output folder called `sub10_area2400_2850` and `sub10_area2400_2850_repeat`. Very creative. For 2,400 steps I trained at half the width and height, then spent 450 steps at the benchmark resolution. I also doubled the sampled gradient fraction to 50%, raised the L2 weight from 6 to 8, grew the model until step 1,700 instead of 1,600 and brought in new SH bands every 400 steps instead of 500. I have the reports and the rendered frames but no pinned revision for that experiment. The public Ultrafast preset still does 3,000 steps at the benchmark resolution.

**9.94 seconds at 27.11 dB.** Ran it again, same seed. **9.93 seconds at 27.10 dB.**

Now look at where the time came from.

<figure class="gs-figure">
  <a href="{{ art }}/scenes.svg"><img class="gs-plot" src="{{ art }}/scenes.svg" width="640" height="368" loading="lazy" alt="The experiment saves 1.10 to 2.04 seconds on each indoor scene and costs 0.09 to 0.52 seconds on each outdoor scene."></a>
  <figcaption>First experiment minus the November 25th Ultrafast sweep, training seconds on the RTX 4090. The repeat has the same split. <a href="{{ art }}/nine-scenes-4090.csv">All 27 measurements</a>.</figcaption>
</figure>

The experiment was slower on every single outdoor scene. Faster on every indoor scene. And the averages hide something else. SSIM went from 0.7935 to 0.7878 and LPIPS from 0.2564 to 0.2620. Both went the wrong way.

<figure class="gs-figure gs-compare">
  <fieldset>
    <legend>Kitchen · held-out camera 224</legend>
    <input type="radio" name="kitchen" id="gs-stock" checked><label for="gs-stock">Ultrafast</label>
    <input type="radio" name="kitchen" id="gs-trial"><label for="gs-trial">Experiment</label>
    <input type="radio" name="kitchen" id="gs-photo"><label for="gs-photo">Photo</label>
    <div class="gs-images gs-kitchen">
      <a href="{{ art }}/kitchen-ultrafast.png"><img src="{{ art }}/kitchen-ultrafast.png" width="1558" height="1039" loading="lazy" alt="Ultrafast reconstruction of the bulldozer and woven placemat"></a>
      <a href="{{ art }}/kitchen-trial.png"><img src="{{ art }}/kitchen-trial.png" width="1558" height="1039" loading="lazy" alt="Experimental reconstruction of the same view, with softer weave and tread detail"></a>
      <a href="{{ art }}/kitchen-photo.png"><img src="{{ art }}/kitchen-photo.png" width="1558" height="1039" loading="lazy" alt="The held-out photograph of the yellow bulldozer"></a>
    </div>
  </fieldset>
  <figcaption>Watch the tread and the weave of the placemat. This is a detail from DSCF0880.JPG. Click to see the whole frame. Ultrafast scored 32.18 dB on this view, the first experiment 31.35.</figcaption>
</figure>

The bit that gets me is that if you'd shown me this picture in May, I'd have spent the next half hour moving the camera around the bulldozer, absolutely delighted that it worked.

Now I'm looking at a placemat trying to decide if I'd give it half a second back.

I think I would.
