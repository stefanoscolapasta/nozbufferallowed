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
  <a href="#the-last-few-tiles">Nsight captures</a> · <a href="#how-many-steps-am-i-going-to-do-this-for">Densification</a> · <a href="#how-much-memory-does-a-splat-take">VRAM</a> · <a href="#so-did-i-write-the-fastest-trainer">Benchmarks</a> · <a href="#would-i-still-flatten-the-buckets">New A/B tests</a>
</nav>

## Well, it was meant to be a monkey

The idea is to take a bunch of photos of a scene and be able to move a camera through it, including to places where I never took a photo.

I came at this backwards. I work in rendering, and at EA I'd spent a good chunk of time optimizing the *forward* pass of Gaussian splatting. You give me a few million splats and a camera and I have to get you an image in a few milliseconds. Very reasonable thing to spend your time on if you want to ship something with splats.

At some point I started playing with [Gigi](https://github.com/electronicarts/gigi) (thank you Alan, I love that thing), heard about Slang and decided to write a little 2D Gaussian trainer. I was going through [TinyDiffRast](https://github.com/JJBannister/tinydiffrast) at the time. If you're a graphics programmer and the whole differentiable rendering thing hasn't quite clicked, give the *Rasterize Then Splat* part a go.

That was October 2025. By November I could give it a picture and get a bunch of little colored ellipses to arrange themselves into something resembling that picture.

Here are two screenshots of the Gigi graph from back then. If you click on *Target* you'll see the first big decision I had to make. Tiger or capybara?

<figure class="gs-figure gs-compare gs-gigi">
  <fieldset>
    <legend>My 2D trainer in Gigi</legend>
    <input type="radio" name="gigi" id="gs-graph" checked><label for="gs-graph">Overview</label>
    <input type="radio" name="gigi" id="gs-target"><label for="gs-target">Target</label>
    <input type="radio" name="gigi" id="gs-grads"><label for="gs-grads">Gradients</label>
    <input type="radio" name="gigi" id="gs-prune"><label for="gs-prune">Pruning</label>
    <div class="gs-images">
      <a href="{{ '/assets/first_half_gigi.png' | relative_url }}"><img src="{{ '/assets/first_half_gigi.png' | relative_url }}" width="2408" height="1252" loading="lazy" alt="Gigi graph with a tiger image connected to the trainer. The lower branch bins and sorts 2D Gaussians, renders them and passes nine gradients to the parameter update."></a>
      <a href="{{ '/assets/other_half_gigi.png' | relative_url }}"><img src="{{ '/assets/other_half_gigi.png' | relative_url }}" width="1904" height="729" loading="lazy" alt="Pruning in Gigi. A prefix sum and scatter pack the surviving Gaussians and their Adam state into matching slots."></a>
    </div>
    <div class="gs-gigi-note" aria-live="polite">
      <span>Orange boxes are compute shaders. Purple boxes are buffers and textures. Follow the wires from left to right, or pick a detail above.</span>
      <span>The tiger's plugged in. The capybara is waiting its turn.</span>
      <span>The nine wires below <code>input_gaussians</code> carry the gradients of position (x, y), color (r, g, b), scale (x, y), opacity and rotation. One buffer per component.</span>
      <span>If I throw away splat 17 and move splat 42 into its slot, I'd better move 42's optimizer history too. Otherwise it inherits 17's bad habits.</span>
    </div>
  </fieldset>
  <figcaption>Full screenshots · <a href="{{ '/assets/first_half_gigi.png' | relative_url }}">Training</a> · <a href="{{ '/assets/other_half_gigi.png' | relative_url }}">Pruning</a></figcaption>
</figure>

I wanted to be able to put a breakpoint somewhere between “this pixel is too blue” and “move this Gaussian a little to the left”. In Gigi I could actually follow the wire. Have a look at `mean_gradient_accum_x` under *Gradients*. That's the one.

In December I added a dimension. By February I had a 3D trainer in Gigi which worked, for a fairly generous definition of the word “worked”, on one scene. I spent March and April getting it to run on its own, with Python recording the work through SlangPy.

Here's May 3rd.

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

With the [projection fixed](https://github.com/electronicarts/perf-gs/tree/40b2b05/outputs/train/suzanne_10k_fixed_proj), the same 10,000 steps took **14 minutes and gave me 41.62 dB**. Then I let the trainer add and remove splats. At step 500 it [split 1,636, cloned 68 and threw away 81](https://github.com/electronicarts/perf-gs/blob/40b2b05/outputs/train/suzanne_v2_10k/densify_log.jsonl#L1). My 1,980 points had become 3,603 in one go.

[17 minutes and 7 seconds. 44.70 dB.](https://github.com/electronicarts/perf-gs/tree/40b2b05/outputs/train/suzanne_v2_10k) Three minutes slower and I was delighted. It had a face.

This is why, for the rest of this post, I'll be quite pedantic about which images we're measuring. Take every eighth camera out, never train on it, and at the end put the camera back and render it. PSNR is a logarithmic way of expressing how far off the photograph we are. Higher is better. Compute it **per image** and then average. Taking the log after averaging the squared errors gives you a different number. [Guess how I know.](https://github.com/electronicarts/perf-gs/commit/0afae58)

## Who gets to write the gradient?

A splat is a little 3D ellipsoid with a position, rotation, scale, opacity and some color information. Project it and you get a fuzzy ellipse. For each image tile I make a list of the ellipses touching it, sorted front to back. A thread owns a pixel, walks its list and blends.

Just to give you an idea of how far I'd planned ahead, [my first sort](https://github.com/electronicarts/perf-gs/blob/66b4267/shaders/rasterize/tile_binned/sort.slang#L13-L68) had 256 threads cooperatively load a tile's list into shared memory. Then 255 of them waited while **one thread did an insertion sort**. I had a very effective way of making sure this never got too expensive. I threw away everything after the first 1,024 entries.

Fine for a monkey. We'll see how well that would have worked on a tree stump. [The next day](https://github.com/electronicarts/perf-gs/blob/c84ac53/shaders/rasterize/tile_binned/bin_emit.slang#L1-L12) I was already counting how many tiles each splat touched and giving each pair a slot in one big array. Eventually I got those pairs through a [GPU radix sort](https://github.com/electronicarts/perf-gs/commit/a1bae3c) and considered the matter closed.

Say the first splat covers 80% of my pixel. The next one covers half of what's left. Its color contributes 10% to the image. There's still 10% left for whatever's behind it.

Now I compare the image with the photo, get a loss, and work out how much changing each parameter would change that loss. The color derivative for the second splat is lovely. Multiply the incoming color gradient by 0.1. The opacity derivative is a little more annoying. Making that splat more opaque also hides some of whatever was behind it.

Here's [what I wrote](https://github.com/electronicarts/perf-gs/blob/66b4267/shaders/rasterize/tile_binned/backward.slang#L106-L121) for the RGB part.

```hlsl
float3 dC_dalpha = c_i * T_i - C_behind / denom;
float dL_dalpha = dot(dL_dC, dC_dalpha);
```

`T_i` is the fraction of the pixel left when I get here. `C_behind` is the contribution of everything behind me *as it appears in the finished pixel*. So it already includes a factor of `1 - alpha`. That's the `denom` I'm dividing out, with a guard for very opaque splats. Try it on two identical reds with an opaque one at the back. The two terms cancel. Make the front one as transparent as you like, the pixel is still red.

So why am I doing calculus if Slang has automatic differentiation? Well, I could ask Slang to differentiate the entire loop. Now I need to keep or reconstruct the intermediate state of a loop whose length depends on which way my camera is pointing. And I'd quite like to have a say in how that work gets distributed across the GPU.

I drew the line at **one splat**. I handle the order, blending and storage. Slang gets a small function that evaluates one ellipse at one pixel.

```hlsl
bwd_diff(evalGaussian2DFromCov)(
    pixel_center, dp_mean_2d, dp_cov2d, dp_opacity, dL_dalpha);
```

That last argument is the derivative I just worked out by hand. Out come the gradients of the ellipse's center, covariance and opacity. I can feed the first two into the backward version of my projection function and get all the way back to 3D. I also had a separate loss on the image alpha and managed to get [its derivative wrong](https://github.com/electronicarts/perf-gs/commit/079bc3b) along the way.

Once I've summed those contributions, Adam uses the gradient and its recent history to update the parameters. Pick another camera, render again, repeat. That's a training step.

Here's the arithmetic that kept bothering me. At the usual **30,000 steps** my original 100 seconds bought me **3.33 ms per step**. To get to ten seconds I'd have **0.33 ms**. That's about a fiftieth of a 60 Hz frame, and I have to differentiate the bloody thing too.

The interesting bit, GPU-wise, is what happens when I have my answer. Where do I put it?

Here's the end of the inner loop in [my first backward shader](https://github.com/electronicarts/perf-gs/blob/66b4267/shaders/rasterize/tile_binned/backward.slang#L139-L157). One thread per pixel. This is just the position.

```hlsl
InterlockedAdd(grad_mean_x[g_idx], toFixed(dp_mean.d.x));
InterlockedAdd(grad_mean_y[g_idx], toFixed(dp_mean.d.y));
InterlockedAdd(grad_mean_z[g_idx], toFixed(dp_mean.d.z));
```

The `.d` is the derivative Slang worked out for me. [`toFixed`](https://github.com/electronicarts/perf-gs/blob/66b4267/shaders/common/types.slang#L48-L52) was literally `int(f * 65536.0)`. That let me use integer atomics. It also meant that if a thousand pixels each contributed 0.00001, I'd very carefully add up a thousand zeroes. *When* you round matters.

Remember the nine wires in Gigi? Going to 3D added a z coordinate, a third scale and replaced one angle with a four-component quaternion. Same opacity, same three colors. **Fourteen atomic adds**. Per entry I visited. Per pixel.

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

How much did that buy me? I still have both approaches, so I put today's versions through the same GPU step on the 4090 while writing this. Stump, first camera. Render, loss, backward, all the way through Adam.

<figure class="gs-figure">
  <a href="{{ art }}/step.svg"><img class="gs-plot" src="{{ art }}/step.svg" width="640" height="164" loading="lazy" alt="Switching from per-pixel to tiled per-splat backward cut the GPU step from 13.38 to 3.59 ms. Raster backward alone fell from 11.21 to 1.40 ms."></a>
  <figcaption>One fixed model, 8×8 tiles, all pixels, SH0. Median of 36 steps per version, in milliseconds. I restored the splats before each step. <a href="#would-i-still-flatten-the-buckets">How I timed it</a> · <a href="{{ art }}/step.csv">Measurements</a></figcaption>
</figure>

**9.8 ms gone from a 13.38 ms step.** The forward pass took 1.41 ms both ways. I'd got the backward pass down to 1.40 ms. I went from spending eight times as long differentiating the picture as I did drawing it, to a tie.

Even 3.59 ms is over my 3.33 ms budget, and I haven't told you the catch yet.

I'm splat number 67. How on earth do I know how much of the pixel is left for me?

## Splat number 67

The transmittance reaching me is the product of `(1 − alpha)` for every splat in front of me at this pixel. Replaying 66 splats to find that out would be silly. Replaying them again for number 68 would be particularly silly.

I borrowed the idea of checkpointing from [Taming 3DGS](https://arxiv.org/abs/2406.15643). During the forward pass, at the start of every group of 32 entries in the tile list, save the accumulated RGB and transmittance for each pixel. Four half floats, eight bytes. Call those 32 entries a *bucket*.

Counting from one, my bucket starts at 65. I load its checkpoint. Lanes 0 and 1 have computed the opacities of 65 and 66. I need their two factors multiplied together. Lane 3 needs those two and mine. That's an exclusive prefix product, which we can do across a warp.

There's a little trick here that took me a while to appreciate. Remember that opacity derivative? I need to know how much color is behind me. I have the finished pixel. If I know what everybody in front contributed, I can just subtract that and my own contribution.

Better still, the only thing I'm going to do with that color is dot it with the incoming RGB gradient `g`. Everybody in the warp is looking at the same pixel, so everybody has the same `g`. I can take the dot product *first*. Now each lane has two numbers.

```hlsl
float a = 1.0 - alpha;
float b = alpha * dot(g, color);
```

Suppose the lane on my left has `(a_lo, b_lo)`. It contributes `b_lo` and lets through a fraction `a_lo` of my contribution. Together we behave exactly like one splat as far as the next guy is concerned. Here's the interesting bit of the [actual loop](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/rasterize/tile_binned/backward_persplat.slang#L60-L96), simplified to one pixel.

```hlsl
for (uint d = 1; d < 32; d <<= 1)
{
    uint src = lane >= d ? lane - d : 0;
    float a_lo = WaveReadLaneAt(a, src);
    float b_lo = WaveReadLaneAt(b, src);
    if (lane >= d)
    {
        b = b_lo + a_lo * b;
        a = a_lo * a;
    }
}
```

Read from one lane away, then two, four, eight and sixteen. Five rounds and even lane 31 knows the answer. There's a small off-by-one waiting for us here. That answer **includes** my splat. For number 67 I want the answer in lane 1, just after number 66. For ordinary alpha blending I can recover its `a` by dividing mine by `1 - alpha` and save a sixth shuffle. When the extinction model can push that divisor too close to zero, I read the previous lane instead. Multiply by the transmittance I saved at 65 and I'm in business.

The flat shader does this for two pixels at a time. There's a dependency between the five rounds for one pixel, but the other pixel's shuffles can get going while I'm waiting.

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

Say three tiles have 73, 245 and 81 entries. I need space for 3, 8 and 3 buckets. But what if the furthest anybody got in the second tile was entry 34? I've reserved eight buckets and only two have any work. The other six never make it onto the [job list](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/rasterize/tile_binned/live_buckets.slang#L42-L70).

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

I love the register row. Did I spend all that time worrying about register pressure only to use **more** registers?

I went back into the captures and selected just the dispatch that blends the splats backwards. On the 17th, an average SM had about 39,657 registers allocated and 19.4 warps resident. On the 20th it had 53,349 registers allocated and 34.7 warps resident. Divide by the number of threads living there at the time and you get **about 64 registers allocated per resident thread in the first version and 48 in the second**. Each thread got a smaller share. A lot more of them fit.

<details class="gs-notes">
  <summary>Where the 64 and 48 come from</summary>
  <p>A 3090 can keep <a href="https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#occupancy">48 warps per SM</a>, with 32 lanes each. Median occupancy across the isolated July 17th dispatches was 40.34%. So 39,657 ÷ (48 × 0.4034 × 32) ≈ 64. On the 20th it was 72.36%. These are estimates of hardware allocation, including rounding. The compiler's count of registers used can be lower.</p>
  <p>I took the longest dispatch inside each backward range to leave out projection and list building. The median time for that dispatch alone went from 6.59 to 5.81 ms. Here's the <a href="{{ art }}/nsight-bonsai-dispatches.csv">data for all 123 dispatches</a> and the <a href="{{ art }}/trace_dispatches.py" download>script I used to read the two traces</a>.</p>
</details>

So what did I get for all that trouble? **0.72 ms off the backward pass, 0.76 ms off the whole frame.** About 4.6% of the frame. At 15.71 ms I was still almost five times over my budget for a 30,000-step run in 100 seconds. And this was one camera looking at one bonsai.

The [throughput counters](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-system-architecture.html) are relative to each unit's own sustained peak. At roughly 10% of peak DRAM throughput across the full backward range I had plenty of external bandwidth left in this pass.

Scroll back to the start of that same July 17th frame, though, and there's a little 0.57 ms pass called `clear_grads`. **7.2% SM throughput. 90.5% DRAM throughput.** All that bandwidth to write zeroes.

I'll come back to those zeroes.

## How many steps am I going to do this for?

While I was messing around with the backward pass I was also trying to figure out why I had to run it 30,000 times.

You can pretty much follow this train of thought by looking at the default arguments to my training script. On [July 9th](https://github.com/electronicarts/perf-gs/blob/08ed31d/scripts/v2_train.py#L71-L81) Bicycle gets 30,000 steps. On the [10th](https://github.com/electronicarts/perf-gs/blob/0f2bdea/scripts/v2_train.py#L71-L81) it gets 10,000. On the [12th](https://github.com/electronicarts/perf-gs/blob/0afae58/scripts/v2_train.py#L148-L158) it gets 7,000. By the [13th](https://github.com/electronicarts/perf-gs/blob/fa3701b/scripts/v2_train.py#L151-L161) I'm down to 3,000.

Suddenly my ten seconds buy me **3.33 ms per step** again. There's just the small matter of getting the same picture.

I can't simply kill the old run at step 3,000. At that point the [position learning rate](https://github.com/electronicarts/perf-gs/blob/fa3701b/scripts/v2_train.py#L780-L794) would still be 63% of what I started with, and the trainer would be expecting to add splats for another 12,000 steps. I compressed the exponential decay so I'm down to 1% by then and moved the end of growth to step 1,900. Now I've got 1,100 steps to polish whatever geometry I've managed to come up with.

Consider a splat sitting across two spokes of a bicycle wheel and the bit of background in between. Moving it to the left helps one spoke. Moving it to the right helps the other. Averaged over the footprint, the position gradient can be beautifully close to zero. Congratulations, we've converged to a blurry wheel.

At some point you need more primitives. This is *densification*. The [original 3DGS](https://arxiv.org/abs/2308.04079) algorithm looks at how hard the optimizer is trying to move the splat on screen. Above a threshold, clone a small one or split a large one. Quite an ingenious way of getting a signal almost for free. But if I decide I need more detail, why is the answer always *one more splat*? And in which direction?

What I liked about [SAD-GS](https://vcai.mpi-inf.mpg.de/projects/SAD-GS/) was that we already have a pretty good description of what's missing. It's in the photograph.

Take a little patch of the image. Compute the image gradient at each pixel and average the outer products of those gradients. That's a 2×2 structure tensor. The nice thing about squaring the directional change is that the light-to-dark edge of a spoke and the dark-to-light edge on the other side **reinforce** each other.

You might expect me to work out which way the spoke is pointing. Here's [all I actually use](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/densify/score_structure_aware.slang#L146-L155) from that tensor.

```hlsl
float lambda1 = _principal_eigenvalue(sbar);
float inv_lambda_min = sqrt(max(lambda1, 0.0)) + EPS;

float eta_x = len_vx * inv_lambda_min;
float eta_y = len_vy * inv_lambda_min;
float eta_z = len_vz * inv_lambda_min;
```

One number for how quickly the image is changing in the direction of greatest change. I multiply the projected length of each of the splat's three axes by that same number. If one stretches over eight pixels and another barely covers one, the first one gets eight times the score in this view. Move the camera round the wheel and the answer can change.

Accumulate that evidence over several views and one parent can turn into a little grid of children, with a different number along each axis. You can put a lot of detail in the right place early, while there are still plenty of steps left to optimize it. That was the appeal of the 3,000-step schedule in the paper. Cutting the budget by a factor of ten leaves very little time to fix a bad guess.

This got me very excited, so naturally I implemented it wrong.

Take one axis of a Gaussian with standard deviation σ. Split it in two, make each child half as wide and put their centers at ±σ/4. Sounds fairly reasonable, right?

The variance of that equal-weight mixture is the variance *inside* the children plus the variance of their centers. That's σ²/4 + σ²/16, or **5/16 of what I started with**. I'd just thrown away most of the spread along the very axis I wanted to cover.

<figure class="gs-figure">
  <a href="{{ art }}/split.svg"><img class="gs-plot" src="{{ art }}/split.svg" width="640" height="236" loading="lazy" alt="The first split piles both children near the center. Wider spacing restores the variance of the parent."></a>
  <figcaption>Dashed line, the parent. Solid line, the equal-weight mixture. The ticks are the child centers. Matching the variance still leaves us with a different shape.</figcaption>
</figure>

Put the centers at ±(√3/2)σ instead and the two terms add up to σ². That's where the slightly mysterious `sqrt(12)` in the [spacing code](https://github.com/electronicarts/perf-gs/blob/fa3701b/shaders/densify/split_anisotropic.slang#L54-L72) comes from.

```hlsl
const float SQRT12 = 3.4641016151377544;
float3 sep = (scale / nf) * SQRT12;
float3 local = coord * sep;
child.mean = parent.mean + mul(R, local);
```

For two children, `nf` is 2 along that axis and `coord` is either −½ or +½. `R` rotates the little grid back into world space. Imagine paying for thousands of gradient updates to grow back something you keep shrinking every time you split.

The [July 13th commit](https://github.com/electronicarts/perf-gs/commit/fa3701b) says 23.5 to 24.15 dB. I changed other settings in there too, so I can't tell you how much of that was the spacing. I can tell you exactly how much variance I was missing :)

The other end of this problem is fairly obvious once you've asked for a 2×2×2 split. That one decision just gave you seven extra splats to project, sort and optimize on every subsequent step. Suppose there's room for three. Which three of the eight children do you keep?

In the [current implementation](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/densify/rank_families.slang) I can split along the strongest axis first, then the next, and stop at a complete 2×2×1 family. Four children, three extra slots. Competing proposals are ranked by gradient per child. During growth I do the structure-aware pass every 500 steps, with cheaper gradient-based splits and clones in between at 100-step intervals. In Ultrafast, growth ends at step 1,600. That leaves 1,400 updates to settle the result.

## Garden is taking too long

On [July 23rd](https://github.com/electronicarts/perf-gs/blob/8fe1a20/README.md#performance) I had my first really nice number. **72.6 seconds at 26.61 dB** across all nine scenes. Quarter resolution, even indoors, SH0, so a single color per splat. An RTX 3090. Different card from the 4080 I'd written about, but both numbers were on the right side of my original bet.

Then I went down the list. Room, 43.5 seconds. Bonsai, 48.4. Bicycle, 81.4.

Garden, **109.4**.

There's quite a lot of garden behind you when you're looking at a particular bit of garden. I was [already sorting the splats in Morton order](https://github.com/electronicarts/perf-gs/blob/8fe1a20/src/trainer/training/densification.py#L211-L221) after each growth step. Interleave the bits of x, y and z and sort on the result. Points close together in memory now tend to be close together in space. Put a box around each group of 128 and I can throw the whole group out for this view with [a few plane tests](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/rasterize/cluster_cull.slang#L98-L110).

For each plane, pick the corner of the box furthest *inside* the frustum along that plane's normal. If even that corner is outside, there's no point projecting any of the 128 splats. This will turn out to be worth a surprising amount of time, including in the optimizer.

What about all the splats that *are* in front of me? I'd been using 16×16 tiles since the monkey. I [cut both dimensions in half](https://github.com/electronicarts/perf-gs/commit/280645b).

Smaller tiles make more lists and can duplicate a splat into more of them. But a tiny ellipse touching a corner now gets tested against at most 64 pixels in that tile instead of 256. And those eight-byte checkpoints? One bucket's worth of them just went from 2 KiB to 512 bytes.

By [August 7th](https://github.com/electronicarts/perf-gs/blob/5be861b/README.md#results) Garden had gone from **109.4 to 71.4 seconds**. Bicycle went from 81.4 to 53.2. All nine got faster. The average was **47.2 seconds at 26.60 dB**. Under a minute, and I'd lost a hundredth of a dB.

That's 25.4 seconds back across [a fortnight of changes](https://github.com/electronicarts/perf-gs/compare/8fe1a20...5be861b). How much was just the tile size? I'd love to tell you I timed that in isolation. I have a commit message claiming a 2× speedup with absolutely no indication of what I timed. Very helpful, Stefano. I went back and ran that experiment again for this post. We'll get to it.

## What if I only did a quarter of the backward pass?

It's quite easy to come up with a way of making a trainer much faster if you don't particularly care about the image that comes out of it.

One thing I did want to keep was the full forward image. I use SSIM as part of the loss, and its estimate of local contrast, amongst other things, comes from an 11×11 neighborhood. I'd like the neighboring pixels to be there even if I only intend to backpropagate through a few of them.

So, render the image. Compute the loss. Keep a quarter of the image gradients, multiply those by four, zero the others. Now the important bit. **Don't run the same loop over 64 pixels and multiply by zero 48 times.** Give the backward pass a compact list of the selected pixels.

I used [spatiotemporal blue noise](https://arxiv.org/abs/2112.09629) to spread the samples out. The little detail I like is that the mask advances every time I come back to *that camera*. If I train on the kitchen sink, leave to go look at the fridge for a while and come back, I want the next slice for the sink.

Here's [where those missing pixels actually save me work](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/rasterize/tile_binned/backward_persplat.slang#L575-L594).

```hlsl
for (uint k = lane; k < visit_count; k += RASTER_BUCKET_SIZE)
{
    uint p = stbnPixelAtSlot(stbn_table, stbn_base, k);
    gs_stbn_visit[warp_idx][k] = p;
    gs_checkpoints[warp_idx][k] = raster_checkpoints[cp_base + p];
}
```

Say the mask picked pixels 3, 7, 12 and so on. Lane 0 fetches the checkpoint for pixel 3, lane 1 fetches pixel 7's, lane 2 fetches pixel 12's. They put them next to each other in shared memory. When the warp goes back to being 32 splats, everybody visits those pixels in the same order. The prefix scan still works.

<figure class="gs-figure">
  <a href="{{ art }}/sampling.svg"><img class="gs-plot" src="{{ art }}/sampling.svg" width="640" height="293" loading="lazy" alt="Reducing the supervised fraction from 100% to 25% saves 7.5 seconds. Going to 10% saves only another 1.1 seconds and loses 0.443 dB."></a>
  <figcaption><a href="https://github.com/electronicarts/perf-gs/blob/04e2efa/docs/stbn_pixel_sampling.md#measured-results">Early 3090 sweep</a>, nine scenes at quarter resolution, 3,000 steps, seed 42. This version picked a fixed count per tile. The <a href="https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/stbn_pixel_sampling.md">shipped mask</a> takes a quarter of each slice, so the count varies across tiles.</figcaption>
</figure>

By the time I did [this sweep](https://github.com/electronicarts/perf-gs/blob/680aac4/docs/stbn_pixel_sampling.md#measured-results), the dense version was down to 40.4 seconds. That gives me a nice clean comparison. **40.4 to 32.9 seconds**, 7.5 seconds saved by sampling a quarter, for 0.18 dB. Asking for 10% (six pixels per tile) bought me another 1.1 seconds and cost another 0.44 dB.

Naturally I tried 2%.

In a [later SH3 sweep on the 4080](https://github.com/electronicarts/perf-gs/blob/d32e2ba/docs/benchmark_results.csv) going from 10% to 2% took me from 35.9 seconds to **39.8**. And from 26.23 dB to 23.68. I was using a fifth as many pixels and ending up with an extra **million splats** on average, 4.74 million instead of 3.70. The gradients I was cheerfully throwing away also helped decide how big the model got.

Time to look at what else I was paying for.

## The fastest way I found to clear a buffer

In October I took a [GPU timestamp profile of Bicycle](https://github.com/electronicarts/perf-gs/blob/20bccb4/docs/performance_bottlenecks_20261008.md) on the 4080. Fixed camera at step 1,560, about 1.64 million live splats in 3 million slots, 10% of the pixels, 48 repeats with the learning rates zeroed. I'd turned on third-degree spherical harmonics (SH3), so a splat could now change color depending on which way you looked at it.

Updating the extra color coefficients with Adam took **1.24 ms**. Radix sort took **1.15 ms**. The entire raster backward, projection included, took **0.93 ms**.

Remember those zeroes? There were six buffers holding the intermediate gradients of the projected splats. In that profile I cleared 144 MB in 0.20 ms. In the later build with room for 7 million splats, six buffers at eight bytes per entry came to **336 MB** per step. About a terabyte of perfectly good zeroes over 3,000 steps.

The last consumer of those gradients is the shader that takes them back into 3D. It already knows which slot it's working on. So I had it reset the slot after reading it. The dedicated clear went away. Projection backward got a little slower. Fair enough.

There was one more perfectly good way of writing a lot of zeroes here. Read six zeroes, put them in registers, write six zeroes back. So [the actual clear](https://github.com/electronicarts/perf-gs/blob/04e2efa/shaders/rasterize/tile_binned/projection_backward.slang#L55-L66) has this little test. I've shortened the names.

```hlsl
if ((mx | my | a | b | c | amplitude) != 0)
{
    grad_mean2d_x[gid] = grad_mean2d_y[gid] = 0;
    grad_conic_a[gid] = grad_conic_b[gid] = 0;
    grad_conic_c[gid] = grad_amplitude[gid] = 0;
}
```

They're signed fixed-point integers, so I can OR the bits together. A +7 in `mx` and a −7 in `my` would fool an addition. Good luck getting them to cancel in a bitwise OR. The values I loaded are still in my locals, ready to differentiate the projection.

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

Across the nine scenes on the 4080, with all pixels and SH3, [November 13th](https://github.com/electronicarts/perf-gs/blob/d32e2ba/docs/benchmark_results.csv) to [November 14th](https://github.com/electronicarts/perf-gs/blob/907f7f6/docs/benchmark_results.csv) was **41.8 to 36.0 seconds**. Both scores round to 26.82 dB. That's about 1.93 ms per step averaged over the entire run. I'll take it.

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

A still comes before B in tile 2 and before C in tile 5. Here's what [used to come out of the shader](https://github.com/electronicarts/perf-gs/blob/20bccb4/shaders/rasterize/tile_binned/bin_emit.slang#L117-L120).

```hlsl
keys_hi[write_slot] = ty * num_tiles.x + tx;
keys_lo[write_slot] = key_lo;
values[write_slot] = gid;
write_slot++;
```

And [here it is now](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/rasterize/tile_binned/bin_emit.slang#L27-L51).

```hlsl
tile_keys[pair] = tile.y * num_tiles_x + tile.x;
values[pair] = gid;
```

So where did the depth go? Into the address. In the example above A, B and C emit `[2, 1, 1]` pairs. An exclusive prefix sum gives me their starting addresses, `[0, 2, 3]`. B can finish before A has even started and it'll still write to slot 2.

I can also give each pair its own thread, so the guy unfortunate enough to get a splat covering half the screen doesn't hold up his entire warp emitting pairs. The price is a little binary search over those starting addresses to find out which splat I belong to, plus the initial sort of the splats themselves.

<figure class="gs-figure">
  <a href="{{ art }}/room.svg"><img class="gs-plot" src="{{ art }}/room.svg" width="640" height="291" loading="lazy" alt="Room's GPU step dropped from 12.99 to 8.74 ms. Binning and sorting dropped from 3.98 to 1.44 ms, the largest saving."></a>
  <figcaption><a href="https://github.com/electronicarts/perf-gs/blob/04e2efa/README.md#rasterizer-and-binning">Fixed Room model</a>, RTX 4080, 950k splats, SH3, resident targets, no growth or Mip filter. Other passes include loss, projection backward and Adam.</figcaption>
</figure>

Binning and sorting account for **2.54 of the 4.25 ms** we got back here. So much for my July paragraph.

The rest is worth mentioning too. Invert the 2×2 covariance and evaluate the opacity sigmoid once per splat. Have a lane blend two pixels so they can share a record load. And before evaluating 45 extra SH coefficients, check if the splat made it into *any* tile. In that October Bicycle view, 69% hadn't. The [isolated SH pass](https://github.com/electronicarts/perf-gs/blob/20bccb4/docs/performance_bottlenecks_20261008.md#4-sh-forward-evaluates-invisible-splats--measured-straightforward) went from 0.559 to 0.189 ms with identical visible records.

Don't blindly do that last one in Adam, by the way. A zero gradient today doesn't mean yesterday's momentum is gone. I do [freeze entire culled clusters](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/optimizers/adam.slang#L80-L90), and as we'll see, that changes the result.

Hang on. I just said 36 seconds. Why does the [November 16th run](https://github.com/electronicarts/perf-gs/blob/65b7ec8/docs/benchmark_results.csv) take **45.4**?

I'd changed the recipe and moved the indoor scenes from quarter to half resolution. Twice the width and twice the height. I'd given myself four times as many indoor pixels to train on. With those settings held fixed, the [whole batch of rasterizer, binning, shading and split changes](https://github.com/electronicarts/perf-gs/blob/04e2efa/README.md#rasterizer-and-binning) brought the nine-scene SH3 loop down to **31.0 seconds**. That's 14.45 seconds back, with PSNR going from 26.89 to 26.96 dB.

## How much memory does a splat take?

I used to answer this by adding up the size of its parameters. Very optimistic.

SH3 adds fifteen coefficients per color channel. That's 45 floats. Adam keeps two more numbers per parameter, a running estimate of the gradient and one of its square. Just the two extra moment arrays, at ten million slots, are **45 × 2 × 4 × 10,000,000 = 3.6 GB**. That's before I've stored a single coefficient, let alone drawn anything.

In October I had a configuration that [asked for 16.97 GiB](https://github.com/electronicarts/perf-gs/blob/20bccb4/docs/performance_bottlenecks_20261008.md) on a 16 GiB 4080. Before the viewer. A scene could have fewer than two million live splats and I'd still have paid for the capacity of ten million. That's a rather different problem from the bandwidth I was wasting clearing gradients. It also made me very suspicious of some multi-second pauses I'd seen during growth, although I don't have a page-fault trace to prove it.

I ended up attacking this from three directions.

**Keep less history per parameter.** Store the moments in BF16, keep the parameters in FP32. There's a catch. If every update to a running average is smaller than half a representable step, rounding to nearest can keep giving you the same number forever. [Stochastic rounding](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/common/adam_precision.slang) occasionally rounds the other way, with a probability proportional to the bit you'd have thrown away. In the [old SH3 sweep](https://github.com/electronicarts/perf-gs/blob/04e2efa/README.md#optimizer-precision), average VRAM across thirteen scenes went from 9.20 to 7.53 GiB and time from 27.4 to 25.4 seconds. The nine-scene Mip-NeRF 360 score rounded to 26.96 dB both ways.

I love how little code [the rounding](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/common/adam_precision.slang#L43-L48) takes. This packs both moments into one 32-bit word.

```hlsl
uint packBf16(float lo, float hi, inout uint rng)
{
    uint noise = nextRoundingNoise(rng);
    return ((asuint(lo) + (noise & 0xFFFFu)) >> 16u)
         | ((asuint(hi) + (noise >> 16u)) & 0xFFFF0000u);
}
```

Just look at `lo`. Suppose the bottom 16 bits I'm about to throw out are `0x4000`. Adding a random 16-bit number gives me a carry if it's at least `0xC000`. That's a quarter of the possible numbers. A quarter of the way to the next value, a one-in-four chance of getting there. If those bits were all zero, even `0xFFFF` wouldn't change the answer.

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

Except the camera might have changed the exposure between shots. This is my favorite bit of the [fit](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/src/trainer/data/lens_calibration.py#L45-L89), written out for two points `p` and `q` visible in photos `A` and `B`.

```python
def contrast(L):
    return (L[A, p] - L[B, p]) - (L[A, q] - L[B, q])

x = contrast(log_lens_gain)
y = contrast(log_brightness)
```

Take logs so the multiplications turn into additions. Subtract the photos at `p` and the color of the paint drops out. Do the same at `q`. Both points saw the same change in exposure, so subtract the two answers and that's gone too. Now I can fit `y ≈ strength × x` over lots of pairs. A strength of zero leaves the image alone.

The [Truck experiment](https://github.com/electronicarts/perf-gs/blob/c28a801/docs/camera_falloff_results.csv) took 121 ms to fit that number. At 3,000 steps I got 26.18 dB with a flat response, 26.02 with a fixed cos⁴ falloff, and **27.26 with the fitted one**. On Dr Johnson the fixed version cost me nearly four dB. The fit decided to pretty much leave the images alone.

I also started using stereo matches between training photos to fill some holes in the sparse starting point cloud. In [one nine-scene 4080 comparison](https://github.com/electronicarts/perf-gs/blob/c28a801/README.md#mip-nerf-360-at-3000-steps) at seed 1, stereo and the earlier fixed lens model together took the tuned recipe from 27.18 to 27.74 dB. Setup plus training went from 36.74 to 40.67 seconds. I was quite happy to spend those four seconds.

## So, did I write the fastest trainer?

Of the open-source trainers I actually ran on the same **RTX 4080**, yes.

At this point I had a choice. Spend the time I'd saved on a bigger model, or see how close I could get to ten seconds. I did both. [Ultrafast](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/src/trainer/frontend/settings.py#L109-L119) caps the model at 1.85 million splats, prunes from step 650, stops growing at 1,600, keeps the images on the card and samples a quarter of the pixels. I stopped at SH2. That's nine coefficients per channel instead of sixteen.

**17.62 seconds at 27.13 dB**. The 4080 I'd had in mind in July had beaten my original 100-second target by over a minute. On the same machine, Quality gave me time to fit up to four million splats and bring back SH3. It beat the other four configurations on average held-out PSNR and still finished well before the next one.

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

## Would I still flatten the buckets?

So much for the 4080. Where did the other seven seconds come from? I moved the same Ultrafast preset to a [4090](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/docs/data/NVIDIA_GeForce_RTX_4090_presets_current.csv). **10.51 seconds**, still 27.13 dB. I'd love to take credit for those seven seconds. NVIDIA might have something to say about that.

While writing this in December I got curious about a few of my favorite optimizations. If I took them out of the trainer today, one at a time, would I miss them?

I took the 1,593,548 splats from the Stump video above, froze a forward pass and fed the **same image gradient** to the three backward implementations that are still in the repo.

The first view has 16,224 tiles. The median tile has 222 splats in its list. The longest has 1,922. So, surely the flat version wins?

| Stump view · RTX 4090 | Per pixel | Per splat, tiled | Flat buckets |
| :--- | ---: | ---: | ---: |
| 0 | 11.275 ms | **1.439 ms** | 1.544 ms |
| 40 | 11.147 ms | **1.449 ms** | 1.546 ms |
| 80 | 8.897 ms | **1.221 ms** | 1.275 ms |

Nope.

Transposing the work is still a huge win. Even the current per-pixel reference, which already reduces gradients in a tile, takes 7.3–7.8× as long as the tiled per-splat path. But flattening the buckets **cost** 4.5–7.3% here. The two per-splat paths produced identical values in all fourteen decoded gradient arrays.

On view 0 the difference is 105 microseconds. Building the list takes 24 of those. Blaming the extra pass would be very convenient and would leave me with another 81 microseconds to explain.

My first guess was that I'd made the tiles too small for my clever load balancing to be worth it. Easy enough to check. I put the tiles back to 16×16, recompiled the shaders and ran the same three cameras again.

<figure class="gs-figure gs-replays">
  <a href="{{ art }}/nsight-stump.png"><img src="{{ art }}/nsight-stump.png" width="1945" height="84" loading="lazy" alt="8 by 8 tiles. In this replay, the green backward ranges read 1.40 ms for tiled and 1.46 ms for flat."></a>
  <a href="{{ art }}/nsight-stump-16.png"><img src="{{ art }}/nsight-stump-16.png" width="1945" height="84" loading="lazy" alt="16 by 16 tiles. The green ranges read 2.17 ms for tiled and 2.32 ms for flat."></a>
  <figcaption>Stump, view 0. Two new Nsight Graphics captures on the 4090. Top, 8×8. Bottom, 16×16. Read the green <code>rasterize_backward</code> times from left to right, tiled then flat. Each row is a single replay with its own time scale. Click either one to see how much of the frame the per-pixel version ate.</figcaption>
</figure>

Well, they're both slower. And tiled still wins all three. On view 0 the medians are **2.170 ms tiled and 2.336 ms flat**. Shrinking the tiles saves about a third of this pass either way. Changing the tile size alone doesn't bring back July's result.

By the way, that 16×16 run produced a tile with 3,409 entries. One pixel made it all the way to entry 2,421. Remember my beautifully efficient limit of 1,024?

What I quite like about this experiment is that the bigger tiles more than halved the number of live buckets, from 127,872 to 58,786. Sounds great, until you do the other multiplication.

```text
 8×8     127,872 buckets ×  64 pixels =  8,183,808 pixel slots
16×16     58,786 buckets × 256 pixels = 15,049,216 pixel slots
```

The flat shader stages [one eight-byte checkpoint per slot](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/shaders/rasterize/tile_binned/backward_persplat.slang#L594-L606). That's **62.4 MiB versus 114.8 MiB** to read on this view, before caches. We also changed the workgroup size and the amount of shared memory per group, so I can't charge all that time to the reads.

And I have to reserve space before I know which buckets will be live. With [the same capacity for 16.78 million pairs](https://github.com/electronicarts/perf-gs/blob/fa6cf3e/src/trainer/backend/memory/buffers.py), the checkpoint buffer alone went from 264 to 1,032 MiB. That pretty much accounts for the entire jump in base GPU allocations from 1.69 to 2.44 GiB. Same tree stump. Same camera. Same 1.6 million splats.

<details class="gs-notes">
  <summary>How I timed the replay, with the raw samples</summary>
  <p>For the whole-step comparison earlier, I timed from the start of forward through the end of Adam, including loss, backward and regularization. Zero learning rates, no growth, same checkpoint-writing forward even for the per-pixel shader. I restored the model and cleared optimizer state outside each interval. The forward images matched. The per-pixel step took 3.73×, 4.02× and 3.76× as long as the tiled per-splat step. Here are the <a href="{{ art }}/step_ab.py" download>step script</a> (put it beside replay.py), <a href="{{ art }}/step.csv">raw samples</a> and <a href="{{ art }}/step.json">summary</a>. This measures today's implementations, so it can't tell me what my first rewrite saved in July.</p>
  <p>Vulkan GPU timestamps around <code>rasterize_backward</code>, including projection and, where applicable, list compaction. No Adam, gradient clear or forward time in the interval. I replayed 1,245 × 825 views at SH0, with all pixels active and the Mip filter off so all three paths could do the same job. These are diagnostic settings. The video uses the full Ultrafast recipe.</p>
  <p>Per camera and variant I discarded 12 warm-ups and took the median of 36 measurements, cycling through all six orders. The two per-splat paths agreed exactly within each tile size. Relative L2 error against the per-pixel gradient stayed below 0.060%. The 8×8 <a href="{{ art }}/replay.json">summary</a> and <a href="{{ art }}/replay.csv">CSV</a> and the 16×16 <a href="{{ art }}/replay16.json">summary</a> and <a href="{{ art }}/replay16.csv">CSV</a> include the timings. The memory figures cover base trainer buffers, excluding sampler resources and driver overhead.</p>
  <p>Run the <a href="{{ art }}/replay.py" download>timing script</a> from the root of <a href="https://github.com/electronicarts/perf-gs/tree/fa6cf3e">this checkout</a> with <code>--ply</code> pointing at an exported Stump model. The exact video snapshot isn't bundled. I used a separate <a href="{{ art }}/live_replay.py" download>capture script</a> to put all three passes in a single Vulkan frame for Nsight Graphics 2026.4.1. The screenshots are from Graphics Debugger's GPU duration view. The hardware counters earlier in the post come from the 3090 traces.</p>
  <p>To repeat the tile test, put <a href="{{ art }}/tiles.py" download>tiles.py</a> beside the scripts and run it from the same checkout. It changes the tile constants in a private copy. Use the scripts it writes in <code>tiles16</code> for this dense, neutral-lens test only. The production lens and pixel sampling paths assume 8×8 tiles.</p>
</details>

What about the blue noise trick? For the next test I went back to 8×8 tiles and kept **the same quarter of the pixels** for both runs. In one I walked the whole tile anyway. In the other I used the [compact loop](#what-if-i-only-did-a-quarter-of-the-backward-pass).

On view 0 I still needed 125,258 of the original 127,872 buckets. Almost every bucket had at least one customer. But the flat backward pass went from **1.503 to 0.929 ms**. Skipping the zeroes saved more than half a millisecond and I got exactly the same gradients.

<details class="gs-notes">
  <summary>Did it hold up on the other views?</summary>
  <p>Yes. Full loop versus compact loop on the 4090 was 1.510 versus 0.896 ms on view 40 and 1.258 versus 0.743 ms on view 80. The compact tiled version was faster again at 0.829, 0.776 and 0.620 ms for views 0, 40 and 80.</p>
  <p>The first slice of the NVIDIA mask selected 256,898 of 1,027,125 pixels. I checked that every selected gradient was scaled by four and every other one was zero. Both flat paths used the same live buckets. All fourteen parameter gradient arrays agreed exactly across all three paths on each view. After a noisy first run I increased the warm-up to 60 and took 120 GPU measurements per variant per view, rotating through all six orders. Here are the <a href="{{ art }}/sparse_replay.py" download>script</a>, <a href="{{ art }}/sparse.json">summary</a> and <a href="{{ art }}/sparse.csv">samples</a>.</p>
</details>

There's an obvious objection to all of this. I've picked a tree stump that has finished training.

## Fine, grow it again

I went back to the 151,997 initial points and ran all 3,000 steps. Eight times. Same GPU, same scene, same seed, with growth, SH2, lens correction and the rest of the Ultrafast recipe back on. Here's what happens if I start without cluster culling or pixel sampling, put them back one at a time, then swap the flat shader for the tiled one.

<figure class="gs-figure">
  <a href="{{ art }}/stump-training.svg"><img class="gs-plot" src="{{ art }}/stump-training.svg" width="640" height="235" loading="lazy" alt="Stump runs took 12.98 seconds without cluster culling or sampling, 9.34 with culling, 7.93 with both, and 7.59 after switching to tiled. Held-out PSNR fell from 27.19 to 26.93 dB."></a>
  <figcaption>Each row keeps the changes above it. The third row is stock Ultrafast. Two runs per row, headless Vulkan on the 4090. Mean loop time including GPU sync, mean trainer PSNR across 16 held-out views. <a href="{{ art }}/stump-training.csv">All eight runs</a> · <a href="{{ art }}/train_ab.py" download>Run script</a></figcaption>
</figure>

The boring box test wins. **3.64 seconds** for rejecting whole clusters. **1.41 seconds** for sampling a quarter of the pixels. And yes, on Stump I got another **0.34 seconds** by undoing one of my favorite July optimizations.

You might also have noticed I lost 0.07 dB by culling things I couldn't see. How on earth did I manage that?

Remember Adam? If I don't touch a splat for twenty views, its momentum sits there waiting for me. If I update it twenty times with a zero gradient, its momentum decays and it can still move. Even the number of splats I ended up with changed. The two dense runs with culling averaged 1,615,065 splats. Without it, 1,645,979. I wouldn't try to explain every hundredth of a dB from two runs, but those are quite literally different trees.

I ran the comparisons in two blocks, reversing the order within each pair. Even with seed 42 the final counts vary a bit. Switching back to tiled saved 4.2% here and the average score slipped by 0.04 dB. I'd want to see the rest of the scenes before changing the default.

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
