#import "templates/jmlr.typ": jmlr
#import "templates/lapreprint.typ": lapreprint

/// The built-in templates by name.
#let templates = (lapreprint: lapreprint, jmlr: jmlr)

/// Lay out a paper with a built-in or a custom template.
///
/// The body of the paper never mentions its template, so the same file works with all of them.
///
/// - template (str, function): A name from `templates`, or a function that takes a dictionary with
///   the arguments below and the body. `--template` on the command line wins over it.
/// - options (dictionary): Extra settings for this template only, passed on as `paper.options`.
/// - title (str): Title of the paper.
/// - subtitle (str, none): Second line of the title.
/// - short-title (str, auto): Title for the page headers.
/// - authors (array): Dictionaries with a `name`, and optionally `email`, `orcid`, and
///   `affiliations`, an array of keys of the next argument.
/// - affiliations (dictionary): Names of the institutions by key.
/// - kind (str, none): What this is, such as "Technical report".
/// - status (str, none): Where it stands, such as "Draft, not peer reviewed".
/// - date (datetime): Date of this version.
/// - license (str, none): License of the text. Nothing is claimed without it.
/// - abstract (content): Summary of the paper.
/// - keywords (array): Keywords as strings.
/// - notes (array): Side notes, dictionaries with a `title` and `content`.
/// - bibliography (content, none): A `bibliography(..)` call. Its path is relative to the paper.
/// - appendix (content, none): Content after the references or before them, as the template likes.
/// - body (content): The paper.
/// -> content
#let paper(
  template: "lapreprint",
  options: (:),
  title: "",
  subtitle: none,
  short-title: auto,
  authors: (),
  affiliations: (:),
  kind: none,
  status: none,
  date: datetime.today(),
  license: none,
  abstract: [],
  keywords: (),
  notes: (),
  bibliography: none,
  appendix: none,
  body,
) = {
  let chosen = sys.inputs.at("template", default: template)
  let layout = if type(chosen) == function {
    chosen
  } else {
    assert(
      chosen in templates,
      message: "unknown template " + repr(chosen) + ", pick one of " + templates.keys().join(", "),
    )
    templates.at(chosen)
  }

  layout(
    (
      options: options,
      title: title,
      subtitle: subtitle,
      short-title: if short-title == auto { title } else { short-title },
      authors: authors,
      affiliations: affiliations,
      kind: kind,
      status: status,
      date: date,
      license: license,
      abstract: abstract,
      keywords: keywords,
      notes: notes,
      bibliography: bibliography,
      appendix: appendix,
    ),
    body,
  )
}
