#import "../template.typ": paper

#let results = json("results.json")

/// Write a number with exactly one decimal.
#let decimal(value) = {
  let tenths = calc.round(value * 10)
  [#calc.quo(tenths, 10).#calc.rem(tenths, 10)]
}
#let percent(value) = [#decimal(value)%]
#let mean(rows, key) = rows.map(row => row.at(key)).sum() / rows.len()

/// Draw one row of dots per model, one dot per seed, on a shared accuracy axis.
#let dot-plot(rows, series, chance) = {
  let label-width = 30%
  let row-height = 20pt
  let ink = blue.darken(30%)
  let height = row-height * series.len()
  let at(value) = value * 1%
  let axis = block(width: 100%, height: height, {
    for tick in range(0, 101, step: 25) {
      place(dx: at(tick), line(angle: 90deg, length: height, stroke: 0.5pt + luma(220)))
      place(dx: at(tick) - 15pt, dy: height + 4pt, box(width: 30pt, align(center, text(8pt)[#tick%])))
    }
    place(dx: at(chance), line(
      angle: 90deg,
      length: height,
      stroke: (paint: luma(110), thickness: 0.8pt, dash: "dashed"),
    ))
    for (index, (key, _)) in series.enumerate() {
      let middle = row-height * (index + 0.5)
      for row in rows {
        place(dx: at(row.at(key)) - 4pt, dy: middle - 4pt, circle(
          radius: 4pt,
          fill: ink.transparentize(25%),
          stroke: 1pt + white,
        ))
      }
      let highest = calc.max(..rows.map(row => row.at(key)))
      place(dx: at(highest) + 9pt, dy: middle - 4pt, text(8pt, percent(mean(rows, key))))
    }
  })
  let names = series.map(((_, name)) => box(height: row-height, align(horizon, text(9pt, name))))
  block(inset: (bottom: 16pt, right: 14pt), grid(
    columns: (label-width, 1fr),
    align: left,
    stack(..names),
    axis,
  ))
}

#show: paper.with(
  title: "First results with jepalib",
  subtitle: "What three JEPA variants do so far, and what is still missing",
  short-title: "First results with jepalib",
  authors: ((name: "violhex"),),
  kind: "Status report",
  status: "Sample, not peer reviewed",
  date: datetime(year: 2026, month: 12, day: 23),
  keywords: ("self-supervised learning", "JEPA", "representation collapse"),
  notes: (
    (title: "Code", content: link("https://github.com/violhex/jepalib")[github.com/violhex/jepalib]),
    (title: "Scale", content: [Small models on small or generated data. No ImageNet run yet.]),
  ),
  abstract: [
    jepalib puts several joint embedding predictive architectures (JEPAs) into one PyTorch package,
    so they can be trained and compared the same way. This report collects what I have checked so
    far. LeJEPA learns useful features on Imagenette, and falls apart without its regularizer. V-JEPA
    picks up motion in generated clips, but misses one of the five pass marks I had set. The official
    I-JEPA weights give the published encoder output, while my linear probe lands 3 points below the
    paper. All of this is small. Nothing here says which variant is better.
  ],
  bibliography: bibliography("refs.bib"),
)

= What this is about

A JEPA sees part of an input and predicts the _representation_ of the rest. It can cheat by mapping
everything to the same vector, which makes the prediction perfect and the features useless. So every
variant needs something against this collapse. I-JEPA @ijepa and V-JEPA @vjepa take their targets
from a slow moving average of the encoder. LeJEPA @lejepa has no such copy and adds a loss instead:

$ cal(L) = (1 - lambda) cal(L)_"prediction" + lambda cal(L)_"SIGReg" $ <loss>

SIGReg pushes the embeddings toward a Gaussian, and $lambda$ sets how hard.

= LeJEPA needs its regularizer

I trained LeJEPA on Imagenette with $lambda = 0.05$ and with $lambda = 0$ in @loss, three seeds each.
The pass marks were fixed before the first run. @lejepa-knn has the accuracy of a k-NN classifier on
the frozen features.

#let lejepa = results.lejepa_imagenette_knn
#figure(
  table(
    columns: (1fr,) * 4,
    align: (left, right, right, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    table.header[Seed][Untrained][$lambda = 0.05$][$lambda = 0$],
    table.hline(stroke: 0.4pt),
    ..lejepa
      .map(row => (
        [#row.seed],
        percent(row.untrained),
        percent(row.sigreg),
        percent(row.no_sigreg),
      ))
      .flatten(),
    table.hline(stroke: 0.4pt),
    [Mean],
    percent(mean(lejepa, "untrained")),
    percent(mean(lejepa, "sigreg")),
    percent(mean(lejepa, "no_sigreg")),
    table.hline(stroke: 0.8pt),
  ),
  caption: [k-NN accuracy of LeJEPA on Imagenette, 10 classes. ViT-S/8 at 128 pixels, 100 epochs, 100
    training and 50 validation images per class.],
) <lejepa-knn>

Without SIGReg the embeddings shrink to a standard deviation of 0.0008, so the model did collapse.
With it they stay at 0.95 to 0.96. These runs used the settings from before I moved the defaults to
the official recipe, and the new defaults have not been trained like this. Imagenette is also an easy
dataset. This shows that the training works, not how good LeJEPA is.

= V-JEPA picks up motion

Here the clips are generated: one square drifts in one of eight directions. A single frame does not
give the direction away, so a linear probe can only read it from motion. I trained a ViT-S for 10,000
steps per seed, once with the moving average encoder and once without that guard.

#figure(
  dot-plot(
    results.vjepa_moving_squares_linear,
    (("untrained", "Untrained"), ("vjepa", "V-JEPA"), ("no_guard", "No collapse guard")),
    12.5,
  ),
  caption: [Linear probe accuracy on the direction of motion. One dot per seed, the number is the mean
    of the three. The dashed line is chance, 12.5%.],
) <vjepa-motion>

#let vjepa = results.vjepa_moving_squares_linear
#let gains = vjepa.map(row => row.vjepa - row.untrained)

V-JEPA gains #decimal(gains.sum() / gains.len()) points over the untrained encoder on
average (@vjepa-motion). *One of the five checks failed.* I had asked for at least 20 points on every
seed, and seed 0 only gained #decimal(gains.first()). The other four passed: V-JEPA does
not collapse, the copy without the guard does and gains nothing, and on still clips the trained
models stay near chance. These runs also came before the change to the official recipe, and V-JEPA has
not been trained on real videos yet.

= The official I-JEPA weights load correctly

I have not trained I-JEPA at full size. What I could check is whether jepalib runs Meta's ViT-H/14 the
way it should.

#figure(
  table(
    columns: (2.2fr, 1fr, 1.4fr),
    align: (left, right, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    table.header[Check][Published][jepalib],
    table.hline(stroke: 0.4pt),
    [Encoder output on one photo], [9 values], [within 0.00005],
    [Training loss, last epoch], [0.1823], [0.181 ± 0.003],
    [CIFAR-100, linear probe], [87.5%], [84.5%],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Meta's I-JEPA ViT-H/14 in jepalib. The loss is on 256 Imagenette images, theirs is on
    ImageNet. The 9 values come from Hugging Face's converter.],
) <ijepa-weights>

The encoder and the loss agree in @ijepa-weights. The probe does not quite. The paper trains it on
random crops and picks the best of several heads, mine sees every image once and only uses the last
layer. That is probably the gap, but I have not tested it.

= What is missing

- A full ImageNet run of any variant.
- The shared benchmark on ImageNet-100. It is built, but has only run on a tiny model, where I-JEPA
  did not pass yet.
- V-JEPA on real videos.
- Training next to the official code on the same data, to see whether the two stay together.
