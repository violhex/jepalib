/// Put citations in parentheses and render captions, which do not compile in classic-jmlr 0.7.0.
#let adapt(content) = {
  set cite(form: "normal")
  show figure: set block(spacing: 18pt)
  show figure.caption: it => {
    set text(10pt)
    set par(first-line-indent: 0pt)
    if it.numbering == none {
      it.body
    } else {
      let label = context [#it.supplement~#it.counter.display(it.numbering)#it.separator]
      grid(columns: 2, column-gutter: 5pt, align: left, label, it.body)
    }
  }
  content
}

/// Lay out a paper in the style of the Journal of Machine Learning Research.
///
/// Works around two things in classic-jmlr 0.7.0: captions do not compile on Typst 0.15, and every
/// first page says the text is CC BY 4.0. Here it only says so if that is the license of the paper.
///
/// The package is imported here, so papers with another template build without a download.
///
/// Options: the arguments of `jmlr` in classic-jmlr. `pubdata` prints a journal header, so only set
/// it for a paper that JMLR has accepted. `kind` and `status` go in front of the abstract. `subtitle`
/// and `notes` have no place in this layout and are left out.
///
/// - paper (dictionary): The arguments of `paper` in template.typ.
/// - body (content): The paper.
/// -> content
#let jmlr(paper, body) = {
  import "@preview/classic-jmlr:0.7.0": jmlr as classic-jmlr

  assert(paper.authors.len() > 0, message: "the jmlr template needs at least one author")
  let authors = paper.authors.map(author => (
    name: author.name,
    email: author.at("email", default: ""),
    affl: author.at("affiliations", default: ()),
  ))
  let affiliations = paper.affiliations.pairs().map(((key, name)) => (key, (institution: name))).to-dict()
  let standing = (paper.kind, paper.status).filter(part => part != none).map(part => part + ".")
  let claims-license(it) = repr(it.body).contains("[CC-BY 4.0, see]")

  show par: it => if paper.license != "CC BY 4.0" and claims-license(it) {
    context if here().position().y < page.height - 1in { it }
  } else {
    it
  }

  classic-jmlr(
    title: paper.title,
    short-title: paper.short-title,
    authors: (authors, affiliations),
    date: paper.date,
    abstract: {
      if standing.len() > 0 { emph(standing.join(" ")) + [ ] }
      adapt(paper.abstract)
    },
    keywords: paper.keywords,
    bibliography: paper.bibliography,
    appendix: if paper.appendix != none { adapt(paper.appendix) },
    ..paper.options,
    adapt(body),
  )
}
