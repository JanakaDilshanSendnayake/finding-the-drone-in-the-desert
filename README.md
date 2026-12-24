# Finding a <s>needle</s> drone in the <s>haystack</s> desert

A radio-controlled jet went down somewhere in the desert. A drone flew over the area and took thousands of photos, looking straight down. Somewhere in one of them is a small dark plane.

The real plane is about 75 pixels long, in photos of 4,624 × 3,472 pixels. That's roughly **one part in 3,000 of the picture**. Checking every photo by eye would take days, and the plane is easy to miss.

![A desert photo with a tiny fake plane circled, and the same spot enlarged](docs/images/needle.jpg)

This is the story of getting a computer to do the looking. It follows [Tim Fan's original search](https://tim-fan.github.io/blog/plane_search/2026/06/21/plane-search.html), with some changes along the way. The idea is to describe every small piece of every photo with numbers, then use those numbers to push the plane towards the top of a list that a person can check.

![The pipeline: photos, DINOv3, then a classifier and CLIP, ending in a short list](docs/images/pipeline.png)

You don't need to read any code to follow along. If you're curious, each step ends with links to the code behind it.

**Contents**

1. [The photos](#1-the-photos)
2. [Describe every patch with numbers](#2-describe-every-patch-with-numbers)
3. [First idea: look for anything unusual](#3-first-idea-look-for-anything-unusual)
4. [Teach a classifier what a plane looks like](#4-teach-a-classifier-what-a-plane-looks-like)
5. [Ask for it in words](#5-ask-for-it-in-words)
6. [The final test](#6-the-final-test)
7. [What we learned](#7-what-we-learned)

---

## 1. The photos

There are three sets, and keeping them apart is what makes the final result believable.

| Set | Colour photos | What it is |
|---|---|---|
| **Scans** | 3,274 | The original search area. The owner later found the plane somewhere else, so **these contain no plane** |
| **Blind test** | 856 | A later flight that did capture the plane. Kept out of all training and tuning, and searched once at the very end |
| **Synthetic** | 10 | Scan photos with a fake plane edited in. Our only examples to learn from |

A set of photos with *no* plane sounds useless, but it turns out to be one of the most valuable things we have. Step 4 shows why.

Most photos also have a thermal version from a second camera. The search uses only the colour ones.

*Code:* [`process`](src/drone_finder/index.py#L59)

---

## 2. Describe every patch with numbers

Raw pixels are a poor way to compare things. Turn a plane by 90 degrees, or let a cloud pass over, and nearly every pixel changes even though it's the same object. We need a description that stays about the same when the object does.

**DINOv3** gives us that. It's a vision model that learned from a huge number of images without anyone labelling them. We use its smallest version (ViT-S/16) exactly as it comes, with no extra training. It divides a picture into patches of 16 × 16 pixels and describes each one with 384 numbers. **Patches that look alike get similar numbers.**

![A photo, its patches coloured by DINOv3's numbers, and the patches similar to the plane](docs/images/dinov3_view.jpg)

On the left is part of a photo with a fake plane. In the middle, patches with the same colour look alike to DINOv3: it separates bushes from sand, and gives the plane a colour of its own, although nobody told it what any of them are. On the right, we picked one patch on the plane and lit up everything similar to it.

*Similar* here means cosine similarity. It compares the direction of two lists of numbers and ignores their overall size.

### Cutting the photo into tiles

Shrinking a whole photo to fit the model would shrink the plane to almost nothing. So we keep full resolution and cut each photo into 48 tiles of 640 × 640 pixels.

**Where the 40 comes from.** DINOv3 always works in patches of 16 × 16 pixels. A tile is 640 pixels wide, and 640 ÷ 16 = 40. So every tile is a grid of 40 × 40 = 1,600 patches. The 16 is fixed by the model. The 640 is our choice: a bigger tile shows each patch more of its surroundings but needs more GPU memory.

![A photo, one of its tiles with its 40 by 40 patches, and one patch of 16 by 16 pixels](docs/images/patch_tile_photo.png)

Here are all 48 tiles on one photo, with two neighbours highlighted:

![A photo covered by overlapping tiles, with two neighbours highlighted](docs/images/tiles.jpg)

Patches at the edge of a tile can't see what lies beyond it, so their descriptions are less reliable. That's why the tiles **overlap**. Where two meet, we drop the outer two rows of patches from each and use the ones further in. Together they cover the photo exactly once, with 289 × 217 = **62,713 patches**.

### Removing a hidden grid

Think of a camera with a dirty lens. Every photo it takes has the same smudge in the same place. The smudge isn't part of the scene; the camera adds it.

DINOv3 does something similar to every tile. A patch's numbers should depend only on **what's in it**, but they also change with **where it sits in the tile**. Here's a made-up example, with one number per patch instead of 384:

| Patch | What it shows | Effect of its position | What DINOv3 gives us |
|---|---|---|---|
| Sand, middle of a tile | 5 | +0 | **5** |
| Sand, corner of a tile | 5 | +3 | **8** |

It's the same sand, yet the computer sees two different things. Every tile carries the same pattern, and the tiles sit side by side, so it repeats across the whole photo as a grid.

**Finding the smudge.** Average thousands of photos from the dirty camera, and the scenes blur into grey while the smudge stays, because it's always in the same place. We do the same with 1,920 tiles, taken from 40 photos with 48 tiles each. (That 40 has nothing to do with the 40 patches; it's just how many photos we used.) For each of the 1,600 positions, we average what DINOv3 said there across all the tiles, and see how far that is from the overall average.

![One tile, then the average of 10, 100 and 1,920 tiles: the content fades and the position pattern stays](docs/images/averaging_tiles.png)

These are real tiles. Each square is one tile of 40 × 40 patches, and the colour shows one measurement taken from the 384 numbers: the one that position affects most. A single tile is speckled by whatever was on the ground. As more tiles are averaged, the speckles fade and only the effect of position is left: here, orange at the top and blue at the bottom.

That was one measurement. The next picture combines all 384 numbers to show how strongly each position is affected overall. Darker means a bigger effect, and it's strongest at the edges and corners.

![A map of the position effect, strongest at the edges and corners of a tile](docs/images/hidden_grid.png)

**Removing it.** We subtract each position's effect from every tile. In the made-up example, the middle becomes 5 − 0 = 5 and the corner 8 − 3 = 5, so the same sand gets the same number again. Here it is on a real photo that wasn't used to measure the pattern:

![A photo, its numbers before the fix with a strong grid, and after it with bushes visible](docs/images/grid_before_after.png)

Before, the position in the tile drowns out nearly everything else in this measurement. Afterwards, **the bushes and tracks appear**, which is what we wanted to measure all along. This is the worst-affected measurement, so most are less dramatic.

Over all the numbers, the same piece of ground seen at two different tile positions went from a similarity of **0.85 to 0.95**, where 1.0 is identical. It isn't perfect, and you can still make out faint tile edges on the right. But without this step, a patch could look unusual, or a bit like a plane, just because of where we happened to cut the photo.

### Making it fit on disk

All 4,140 colour photos give about 260 million patches. At 384 numbers each, that's around 200 GB. Two steps bring it down to 33 GB:

1. **Keep the 128 most informative directions.** Many of the 384 numbers rise and fall together, so they can be combined into fewer with little loss. This is principal component analysis (PCA).
2. **Store each number in one byte** instead of two, by rounding it to one of 255 levels.

The compressed descriptions still match the originals with a similarity of about 0.98. The PCA and the grid pattern were both measured **on the scans only**, so the blind-test photos had no influence even here.

*Code:* [`tile_starts`](src/drone_finder/embed.py#L53) · [`dino_tiles`](src/drone_finder/embed.py#L59) · [`dino_features`](src/drone_finder/embed.py#L81) · [`Compressor`](src/drone_finder/embed.py#L93) · [`similarity`](src/drone_finder/search.py#L29)

---

## 3. First idea: look for anything unusual

A plane doesn't belong in a desert. So perhaps we don't need to say what a plane looks like, and can simply ask for whatever is **least like everything else**.

To score a patch, we find the 100 patches most like it in the other scans, average them, and measure how far our patch is from that average. Sand has near-twins everywhere, so it scores low. A rare object is far even from its closest matches, so it scores high.

Three choices matter here:

- **We compare with a sample.** Comparing 205 million scan patches with each other isn't practical, so we draw 30 random patches from every scan, about 98,000 in all. A sample three times larger was no better at finding the fake planes in a small test.
- **A photo is never compared with itself.** Otherwise an object that covers several patches would match its own neighbours and look ordinary.
- **We use 100 neighbours and not just one.** A single lucky match, such as a second photo of the same scrap, would otherwise make a rare thing look common.

### It doesn't work

To test it, we count how many scans contain something *more* unusual than each fake plane. Those are the photos you'd have to look through first. For a typical fake plane, the answer is **3,122 of 3,274**.

![Histogram of the most unusual spot in each scan, with the fake planes mostly to the left](docs/images/anomaly_scores.png)

A useful method would put the dashed lines to the right of the bars. Most are to the left of the peak, and two are below every single scan. So what did it think was more interesting?

![The most unusual spots: cracked mud, tyre tracks and small plants](docs/images/anomaly_finds.jpg)

Mostly cracked mud, tyre tracks and rough ground seen from close up. They're rare in these photos, so the method did what we asked. **Unusual just isn't the same as plane**, and we never told it what we were looking for.

*Code:* [`Bank`](src/drone_finder/anomaly.py#L44) · [`spots`](src/drone_finder/anomaly.py#L72) · [`score_in_box`](src/drone_finder/anomaly.py#L97)

---

## 4. Teach a classifier what a plane looks like

Now the question is small and direct: **is this 16 × 16 pixel patch part of a plane?** Ask it of all 62,713 patches in a photo, and the highest scores show where to look.

To learn the answer, a classifier needs examples of planes. We have none we may use: the only real ones are in the blind test, and touching those would spoil it. So we make our own.

![The training loop: paste, describe, train, search empty scans, learn from mistakes, test](docs/images/training_loop.png)

### 4.1 Make examples by pasting

We cut out the ten fake planes and paste each one onto random pieces of desert 100 times. Every paste changes the things the classifier **shouldn't** rely on:

| What changes | Why |
|---|---|
| Size, from 30 to 140 pixels | We don't know how big the plane will look from the drone |
| Angle and mirroring | It could have landed facing any way |
| Brightness, from 0.7× to 1.4× | Sun and exposure vary between photos |
| Background | The plane has to matter, not the place |

![Ten pasted planes with their labelled patches outlined in yellow](docs/images/pasted_planes.jpg)

The yellow squares are the patches labelled "plane". We did the pasting, so the labels come for free. A patch counts when the plane covers at least half of it. If the plane is too small to half-cover any patch, we take the one it covers most.

Sizes are drawn so that doubling is equally likely anywhere in the range. A plain random draw would make mostly large planes, when the small ones are harder. Small cut-outs are enlarged at most 2.5 times, because beyond that they turn to mush.

### 4.2 Stop it from learning the background

There's a trap here. If a plane happens to be pasted next to a bush, the classifier might learn "bush" instead. So every piece of desert goes through DINOv3 twice, once without the plane and once with it.

![The same ground without and with the plane](docs/images/with_and_without.jpg)

The ground is identical in both. Only the plane can explain why the label changed, so that's what gets learned.

This gives 71,232 example patches, of which 5,616 are plane. The rest are the same spots without the plane and ordinary ground elsewhere in the tile. We also add 60 random patches from each of the 1,660 training scans (4.5 explains the split), to show the classifier plenty of normal desert.

One more detail matters: the examples go through the same grid removal and compression as the stored photos. If they didn't, the classifier would train on slightly different numbers from the ones it later has to judge.

### 4.3 Train it

The classifier is logistic regression, about the simplest there is. It learns **one weight for each of the 128 numbers**, plus one constant. To score a patch, multiply each number by its weight and add everything up. Above 0 leans towards "plane", below 0 towards "not plane".

Something this simple is enough because DINOv3 has already done the hard part. It's also a safeguard: with only ten planes to learn from, a large model could just memorise them, which is much harder to do with 129 values.

Desert patches outnumber plane patches by far, so a careless classifier could do well by always answering "not plane". We prevent that by giving the two sides **equal total weight**. The price is that a score isn't the true chance of a plane being there. It's only good for ranking.

Here is a first version, trained with every plane of one design hidden from it:

![Scores of desert patches and of plane patches from a hidden design, clearly separated](docs/images/classifier_scores.png)

It gives nearly every patch of the hidden design a score above 0, and only about 1% of desert patches. That sounds excellent, but one photo has 62,713 patches. Even one false alarm per 1,000 patches would mean about 63 in every photo. It needs to be far pickier.

### 4.4 Learn from mistakes

The random desert patches are mostly plain sand, which is easy. What fools the classifier is the rare stuff: scraps, sharp shadows, angular debris. We need examples of exactly those, and this is where the empty scans pay off. **They contain no plane, so anything the classifier finds there is a mistake.**

1. Search every scan with the current classifier.
2. Take the 5 highest-scoring spots in each photo.
3. Add them to the examples as "not plane".
4. Train again, and repeat three times.

![The strongest false alarms before and after three rounds](docs/images/mistakes.jpg)

This is called *hard-negative mining*. Spots must be at least five patches (80 pixels) apart, so that one large object can't take all five places. The mistakes are also given a fixed total weight, equal to that of all the planes. However many pile up, they can't drown out the planes.

Some false alarms survive all three rounds, but you can see why: they're dark, angular and about the right size.

### 4.5 Test it fairly

Can the classifier find a plane it has **never seen**? Think of this as setting a fair exam. If a student has already seen the exact questions, a good mark proves nothing. So before testing on a plane, we hide it during training.

There's a catch. The ten fake planes are really only three designs, seen from different angles:

![The ten fake planes grouped into three designs](docs/images/three_designs.jpg)

So there are two exams:

| Exam | Hidden during training | What it asks |
|---|---|---|
| New angle | Only the plane being tested | Can it recognise a design it knows, from a new angle? |
| **New design** | Every plane of that design | Can it recognise a design it has never seen? |

Take a panelled jet. In the first exam, the classifier still trains on the other three panelled jets. In the second, all four are hidden. **"New design" is the result to trust**, because the real lost plane is new to the classifier too.

**The empty scans are split as well.** In 4.4, the classifier practised on its mistakes in the scans, so it has learned to score those photos low. Using the same photos in the exam would make the plane look better than it deserves. So the 3,274 scans are divided at random:

![3,274 scans split into 1,660 for training and 1,614 for the test](docs/images/scan_split.png)

The split isn't exactly even because each scan was assigned by a coin flip. The ten scans that the fake planes were made from always go in the test part. This split is only for the exam: the final classifier, used in the real search, learns from all 3,274.

**The mark.** You'd check the highest scores first, so the mark is **how many empty scans you'd look at before reaching the plane**. Zero is perfect, and 1,614 is the worst possible. Here is a real case, a panelled jet in the "new design" exam:

![A real ranking: two empty scans score higher than the hidden plane, which comes third](docs/images/counting_mark.jpg)

Two empty scans score higher than the plane, so its mark is 2 out of 1,614. The chart below turns each mark into a percentage of scans.

![Each fake plane's position under anomaly search and under the classifier](docs/images/classifier_vs_anomaly.png)

Blue is step 3 and orange is the classifier in the "new design" exam. Further left is better.

- **Larger planes are found.** All five planes of 99 pixels and up jump to the left. Three of them have at most 2 scans ahead of them.
- **Small ones mostly aren't.** Four of the five planes around 37 pixels stay near the bottom. A plane that small covers only a few patches, so there's little to recognise.

Did learning from mistakes help? This is how many of the 1,614 scans rank ahead of the typical (median) plane:

| Rounds of mistakes | New angle | New design |
|---|---|---|
| 0 | 504 | 523 |
| 1 | 291 | 706 |
| 2 | 66 | 124 |
| 3 | 67 | 130 |

The first round made "new design" *worse* before the next two made it much better, so stopping after one round would have been misleading.

*Code:* [`paste`](src/drone_finder/classify.py#L67) · [`plane_patches`](src/drone_finder/classify.py#L88) · [`make_examples`](src/drone_finder/classify.py#L100) · [`fit`](src/drone_finder/classify.py#L187) · [`mine_and_refit`](src/drone_finder/classify.py#L228) · [`held_out_folds`](src/drone_finder/classify.py#L153) · [`evaluate`](src/drone_finder/classify.py#L246)

---

## 5. Ask for it in words

The classifier looks at one patch at a time, so it can tell that something has a dark, sharp edge but not what the whole thing is. For that we use **CLIP**, a model that learned from pictures and their captions. It turns a picture into a list of 512 numbers and a sentence into another, and **the two lists are similar when the sentence fits the picture**.

![CLIP compares a close-up with a sentence](docs/images/clip.png)

We don't train CLIP at all. We take the classifier's 6,000 best detections, cut a 160 × 160 pixel close-up around each one, and sort them by how well they match "a black remote controlled jet plane crashed in the desert".

![CLIP's ten best matches in the scans, none of which is a plane](docs/images/clip_finds.jpg)

These are its favourites in the scans, where there is no plane. They're wrong, but they're a different kind of wrong: whole crumpled objects, and no longer patches of mud.

- **Why not use CLIP on everything?** It's much slower per place than the classifier, and with hundreds of millions of places to check, even a tiny error rate would bury the plane. The classifier narrows it down and CLIP takes a closer look.
- **Why 160 pixels?** It leaves some ground visible around even the largest plane we trained on. Sizes of 96 and 224 were no better on the fake planes.

### Combining the two

The classifier's scores and CLIP's similarities are on different scales, so adding them would make little sense. We multiply their **ranks** instead. A detection that is 10th on one list and 20th on the other gets 200, and the lowest number wins. To come out on top, it has to do well on both.

To test this, each fake plane joins a list of 2,958 detections, made by a classifier that never saw its design. The numbers show where it lands, and 1 is best:

| Fake plane | Classifier only | CLIP only | Both combined |
|---|---|---|---|
| Small dart, 37 px | 1 | 626 | 4 |
| Panelled jet, 99 px | 1 | 145 | 1 |
| Panelled jet, 132 px | 3 | 2 | 1 |
| Panelled jet, 119 px | 3 | 399 | 9 |
| Detailed jet, 139 px | 147 | 156 | 65 |
| Panelled jet, 127 px | 212 | 10 | 12 |
| Four other small darts | not on the list | – | – |

**CLIP alone does worse than the classifier, but combining them is the safer choice.** Every plane on the list lands in the top 65, while each method alone lets some fall beyond 100. The four missing planes were already dropped by the classifier, and re-sorting can't bring back something that isn't on the list.

It's tempting to try descriptions until this table looks perfect. With so few fake planes, though, one can look great by luck. So we kept the original description, taken from Tim's search.

*Code:* [`close_up`](src/drone_finder/rerank.py#L71) · [`embed_crops`](src/drone_finder/rerank.py#L57) · [`embed_text`](src/drone_finder/rerank.py#L50) · [`rank_detections`](src/drone_finder/rerank.py#L186) · [`test_prompt`](src/drone_finder/rerank.py#L199)

---

## 6. The final test

Everything is now fixed: the classifier, the close-up size, the description and the way of combining ranks. We search the original scans and the later flight together, **once**, and accept whatever comes out. If we changed a setting after seeing the answer, the result would only show that we can tune towards an answer we already know.

| Stage | What's left |
|---|---|
| All photos | 4,130 photos, about 259 million patches |
| Classifier, up to 10 spots per photo | about 41,000 detections |
| Keep the best | 6,000 detections |
| Sort by classifier and CLIP together | a ranked list to check from the top |

This is the first page of that list:

![The first 24 close-ups, with the real plane at number 8](docs/images/final_page.jpg)

**There it is, at #8 of 6,000.**

![The full photo, the plane enlarged, and the patches the classifier reacted to](docs/images/found.jpg)

| Ranking method | This project | Tim's search |
|---|---|---|
| Classifier only | 82 | 1,474 |
| CLIP only | 21 | **2** |
| Both combined | **8** | not reported |

Our classifier ranked the plane much higher than Tim's did, while his CLIP step did better than ours. The two searches differ in their details, so this isn't a strict head-to-head. Within ours, combining the two beat either one alone.

![Map of the later flight with the photo that shows the plane](docs/images/map.png)

Each dot is a photo from the later flight. The orange one is where the drone was when it captured the plane.

The photo that shows the plane was taken from **34.622205, -117.579797** ([open in Google Maps](https://www.google.com/maps?q=34.622205,-117.579797)). That's the drone's position, so the plane itself lies a little way off.

*Code:* [`main`](src/drone_finder/blind_test.py#L38)

---

## 7. What we learned

1. **"Unusual" isn't "plane".** Looking for oddities buried the fake planes under tyre tracks and cracked mud. Saying what we wanted made the difference.
2. **Fake examples were enough.** The classifier had only ever seen pasted planes, yet it put the real one at #82 of 6,000 detections.
3. **Two opinions beat one.** The classifier responds to the look of a patch and CLIP to the object as a whole. The real plane ranked higher with both than with either alone.
4. **The computer narrows it down, and a person decides.** Instead of 4,130 photos, you'd look at one page of close-ups.

### How far to trust it

- **It's one plane in one search.** This shows the method *can* work, not how often it will.
- **The test wasn't perfectly blind.** The real plane had been seen while the data was being checked, before any of this was built. It wasn't used to choose settings.
- **The later flight may have had a small advantage.** The classifier had practised on false alarms from the scans, which may push those photos down the list. Among the later flight's photos only, the plane ranks 25th by classifier, 7th by CLIP and **1st** combined.
- **The tests along the way were small.** They used ten fake planes, in three designs grouped by eye, with one random seed.
- **A smaller plane might be missed.** The real one was about 75 pixels long. Most of the fake ones around 37 pixels never made the list.

### Try it yourself

The [setup guide](docs/setup.md) has the commands for every step. The [notebook](notebooks/plane_search.py) tells this same story with live controls: you can browse all the photos, move the thresholds and type your own descriptions.
