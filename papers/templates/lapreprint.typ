// Adapted from LaPreprint by Rowan Cockett (MIT, see THIRD_PARTY_NOTICES.md), which stopped
// compiling when Typst removed `locate` callbacks and comparing types with strings.

#let orcid-icon = image(
  bytes(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 24 24\"><path fill=\"#AECD54\" d=\"M21.8,12c0,5.4-4.4,9.8-9.8,9.8S2.2,17.4,2.2,12S6.6,2.2,12,2.2S21.8,6.6,21.8,12z M8.2,5.8c-0.4,0-0.8,0.3-0.8,0.8s0.3,0.8,0.8,0.8S9,7,9,6.6S8.7,5.8,8.2,5.8z M10.5,15.4h1.2v-6c0,0-0.5,0,1.8,0s3.3,1.4,3.3,3s-1.5,3-3.3,3s-1.9,0-1.9,0H10.5v1.1H9V8.3H7.7v8.2h2.9c0,0-0.3,0,3,0s4.5-2.2,4.5-4.1s-1.2-4.1-4.3-4.1s-3.2,0-3.2,0L10.5,15.4z\"/></svg>",
  ),
  format: "svg",
  alt: "ORCID",
)

#let default-options = (
  theme: blue.darken(30%),
  font: "Libertinus Serif",
  paper-size: "us-letter",
  logo: none,
  doi: none,
  bibliography-style: "apa",
)

#let spacer = text(fill: gray)[#h(8pt) | #h(8pt)]

#let join-present(items) = items.filter(item => item != none).join(spacer)

#let format-date(date) = date.display("[month repr:long] [day padding:none], [year]")

/// Name the authors the way a page header does, such as "Assran et al., 2023".
#let cite-authors(authors, year) = {
  let names = authors.map(author => author.name.split(" ").last())
  let joined = if names.len() > 2 { names.first() + " et al." } else { names.join(" & ") }
  (joined, str(year)).filter(part => part != none).join(", ")
}

#let render-author(author, numbers) = {
  text(11pt, weight: "semibold", author.name)
  let keys = author.at("affiliations", default: ())
  if keys.len() > 0 {
    super(keys.map(key => str(numbers.position(name => name == key) + 1)).join(","))
  }
  if "orcid" in author {
    h(2pt)
    link("https://orcid.org/" + author.orcid, box(height: 1.1em, baseline: 13.5%, orcid-icon))
  }
}

/// Lay out a paper as a preprint, with a side column on the left.
///
/// Options: `theme` (color), `font`, `paper-size`, `logo` (content), `doi` (without the URL), and
/// `bibliography-style`.
///
/// - paper (dictionary): The arguments of `paper` in template.typ.
/// - body (content): The paper.
/// -> content
#let lapreprint(paper, body) = {
  let options = default-options + paper.options
  let theme = options.theme
  let muted = gray.darken(50%)
  let citation = cite-authors(paper.authors, paper.date.year())

  let side-note(note) = text(7.5pt, {
    if "title" in note {
      text(fill: theme, weight: "bold", note.title)
      linebreak()
    }
    note.content
  })

  let notes = (
    (title: "Date", content: format-date(paper.date)),
    if paper.status != none { (title: "Status", content: paper.status) },
    ..paper.notes,
    if paper.license != none { (title: "License", content: paper.license) },
  ).filter(note => note != none)

  set document(
    title: paper.title,
    author: paper.authors.map(author => author.name),
    keywords: paper.keywords,
    date: paper.date,
  )
  set page(
    options.paper-size,
    margin: (left: 25%, rest: 2cm),
    header: context {
      set text(8pt, fill: muted)
      if counter(page).get().first() == 1 {
        if options.doi != none { link("https://doi.org/" + options.doi) }
      } else {
        align(right, join-present((paper.short-title, citation)))
      }
    },
    footer: context {
      set text(8pt, fill: muted)
      block(width: 100%, stroke: (top: 1pt + gray), inset: (top: 8pt), {
        join-present((paper.status, format-date(paper.date)))
        h(1fr)
        [#counter(page).display() of #counter(page).final().first()]
      })
    },
  )
  set text(font: options.font, size: 10pt)
  set par(justify: true, spacing: 1.1em)
  set math.equation(numbering: "(1)")
  set enum(indent: 10pt, body-indent: 9pt)
  set list(indent: 10pt, body-indent: 9pt)
  set heading(numbering: "1.1")
  set bibliography(title: "References", style: options.bibliography-style)

  show link: set text(fill: theme)
  show ref: set text(fill: theme)
  show cite: set text(fill: theme)
  show bibliography: set text(8.5pt)
  show figure: set block(spacing: 1.8em)
  show figure.caption: it => block(width: 100%, {
    set align(left)
    set text(8.5pt)
    if it.numbering != none {
      let label = context [#it.supplement #it.counter.display(it.numbering)#it.separator]
      text(fill: theme, weight: "bold", label)
    }
    it.body
  })
  show heading: set text(10pt, weight: "regular", style: "italic")
  show heading: set block(above: 1.4em, below: 0.8em)
  show heading.where(level: 1): set text(12pt, weight: "semibold", style: "normal", fill: theme)
  show heading.where(level: 1): set block(above: 1.8em, below: 0.9em)

  if options.logo != none {
    place(top, dx: -33%, box(width: 27%, options.logo))
  }

  block(below: 0.8em, {
    set par(justify: false)
    text(17pt, weight: "bold", fill: theme, paper.title)
  })
  if paper.subtitle != none {
    block(text(13pt, fill: gray.darken(40%), paper.subtitle))
  }
  let numbers = paper.affiliations.keys()
  block(
    above: 1.4em,
    paper.authors.map(author => render-author(author, numbers)).join(", ", last: " and "),
  )
  if numbers.len() > 0 {
    block(
      paper
        .affiliations
        .values()
        .enumerate(start: 1)
        .map(((number, name)) => [#super(str(number))#name])
        .join(", "),
    )
  }

  place(left + bottom, dx: -33%, dy: -10pt, box(width: 27%, {
    set par(justify: false, spacing: 0.6em)
    if paper.kind != none {
      block(below: 1.6em, text(11pt, fill: theme, weight: "semibold", smallcaps(paper.kind)))
    }
    stack(spacing: 1.6em, ..notes.map(side-note))
  }))

  block(width: 100%, inset: (y: 12pt), stroke: (y: 1pt + gray), above: 1.6em, {
    block(below: 0.8em, text(9pt, fill: theme, weight: "semibold")[Abstract])
    paper.abstract
  })
  if paper.keywords.len() > 0 {
    set text(9pt)
    text(fill: theme, weight: "semibold")[Keywords]
    h(8pt)
    paper.keywords.join(", ")
  }

  body
  paper.bibliography

  if paper.appendix != none {
    pagebreak()
    counter(heading).update(0)
    set heading(numbering: "A.1", supplement: [Appendix])
    paper.appendix
  }
}
