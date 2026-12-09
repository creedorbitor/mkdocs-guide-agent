# Retrieval samples

Top-4 chunks returned by Chroma for each sample question. Chroma retrieves
candidates by cosine similarity (`1 - distance`); the final hybrid score is
`0.70 * cosine + 0.15 * IDF lexical coverage + 0.15 * heading match`.
Higher is better.

## 1. How do I add a page to the navigation?

**Needs:** Docs only

**Query sent to the vector DB:** `navigation`

| Rank | Hybrid | Cosine | Lexical | Heading | Source | Section |
|---:|---:|---:|---:|---:|---|---|
| 1 | 0.817 | 0.739 | 1.000 | 1.00 | `docs/user-guide/writing-your-docs.md` | Writing your docs > File layout > Configure Pages and Navigation |
| 2 | 0.774 | 0.678 | 1.000 | 1.00 | `docs/user-guide/writing-your-docs.md` | Writing your docs > File layout > Configure Pages and Navigation |
| 3 | 0.662 | 0.732 | 1.000 | 0.00 | `docs/user-guide/configuration.md` | Configuration > Documentation layout > nav |
| 4 | 0.629 | 0.684 | 1.000 | 0.00 | `docs/user-guide/configuration.md` | Configuration > Documentation layout > nav |

<details><summary>Rank 1 — Writing your docs > File layout > Configure Pages and Navigation (hybrid 0.817, cosine 0.739)</summary>

```text
Writing your docs > File layout > Configure Pages and Navigation (part 1/2)

The nav configuration setting in your mkdocs.yml file
defines which pages are included in the global site navigation menu as well as
the structure of that menu. If not provided, the navigation will be
automatically created by discovering all the Markdown files in the
documentation directory. An automatically created
navigation configuration will always be sorted alphanumerically by file name
(except that index files will always be listed first within a sub-section). You
will need to manually define your navigation configuration if you would like
your navigation menu sorted differently.

A minimal navigation configuration could look like this:

nav:
  - index.md
  - about.md

All paths in the navigation configuration must be relative to the docs_dir
configuration option. If that option is set to the default value, docs, the
source files for the above configuration would be located at docs/index.md and
docs/abou
… (truncated)
```
</details>

<details><summary>Rank 2 — Writing your docs > File layout > Configure Pages and Navigation (hybrid 0.774, cosine 0.678)</summary>

```text
Writing your docs > File layout > Configure Pages and Navigation (part 2/2)

override any title defined
within the page itself.

Navigation sub-sections can be created by listing related pages together under a
section title. For example:

nav:
  - Home: index.md
  - User Guide:
    - Writing your docs: writing-your-docs.md
    - Styling your docs: styling-your-docs.md
  - About:
    - License: license.md
    - Release Notes: release-notes.md

With the above configuration we have three top level items: "Home", "User Guide"
and "About." "Home" is a link to the homepage for the site. Under the "User
Guide" section two pages are listed: "Writing your docs" and "Styling your
docs." Under the "About" section two more pages are listed: "License" and
"Release Notes."

Note that a section cannot have a page assigned to it. Sections are only
containers for child pages and sub-sections. You may nest sections as deeply as
you like. However, be careful that you don't make it too difficult for your
… (truncated)
```
</details>

<details><summary>Rank 3 — Configuration > Documentation layout > nav (hybrid 0.662, cosine 0.732)</summary>

```text
Configuration > Documentation layout > nav (part 1/2)

This setting is used to determine the format and layout of the global navigation
for the site. A minimal navigation configuration could look like this:

nav:
  - 'index.md'
  - 'about.md'

All paths in the navigation configuration must be relative to the
docs_dir configuration option. See the section on [configuring
pages and navigation] for a more detailed breakdown, including how to create
sub-sections.

Navigation items may also include links to external sites. While titles are
optional for internal links, they are required for external links. An external
link may be a full URL or a relative URL. Any path which is not found in the
files is assumed to be an external link. See the section about Meta-Data on
how MkDocs determines the page title of a document.

nav:
  - Introduction: 'index.md'
  - 'about.md'
  - 'Issue Tracker': 'https://example.com/'

In the above example, the first two items point to local files while the third
p
… (truncated)
```
</details>

<details><summary>Rank 4 — Configuration > Documentation layout > nav (hybrid 0.629, cosine 0.684)</summary>

```text
Configuration > Documentation layout > nav (part 2/2)

you may use an appropriate relative URL.

site_url: https://example.com/foo/

nav:
  - Home: '../'
  - 'User Guide': 'user-guide.md'
  - 'Bug Tracker': '/bugs/'

In the above example, two different styles of external links are used. First,
note that the site_url indicates that the MkDocs site is hosted in the /foo/
subdirectory of the domain. Therefore, the Home navigation item is a relative
link that steps up one level to the server root and effectively points to
https://example.com/. The Bug Tracker item uses an absolute path from the
server root and effectively points to https://example.com/bugs/. Of course, the
User Guide points to a local MkDocs page.

default: By default nav will contain an alphanumerically sorted, nested
list of all the Markdown files found within the docs_dir and its
sub-directories. Index files will always be listed first within a sub-section.
```
</details>

## 2. What's today's date?

**Needs:** Time only

**Query sent to the vector DB:** `What's today's date?`

| Rank | Hybrid | Cosine | Lexical | Heading | Source | Section |
|---:|---:|---:|---:|---:|---|---|
| 1 | 0.434 | 0.528 | 0.433 | 0.00 | `docs/user-guide/writing-your-docs.md` | Writing your docs > Writing with Markdown > Meta-Data > YAML Style Meta-Data |
| 2 | 0.415 | 0.499 | 0.433 | 0.00 | `docs/user-guide/writing-your-docs.md` | Writing your docs > Writing with Markdown > Meta-Data > MultiMarkdown Style Meta-Data |
| 3 | 0.394 | 0.563 | 0.000 | 0.00 | `docs/user-guide/choosing-your-theme.md` | Choosing your Theme > mkdocs |
| 4 | 0.383 | 0.547 | 0.000 | 0.00 | `docs/user-guide/configuration.md` | Configuration > Live Reloading > dev_addr |

<details><summary>Rank 1 — Writing your docs > Writing with Markdown > Meta-Data > YAML Style Meta-Data (hybrid 0.434, cosine 0.528)</summary>

```text
Writing your docs > Writing with Markdown > Meta-Data > YAML Style Meta-Data

YAML style meta-data consists of YAML key/value pairs wrapped in YAML style
delimiters to mark the start and/or end of the meta-data. The first line of
a document must be ---. The meta-data ends at the first line containing an
end deliminator (either --- or ...). The content between the delimiters is
parsed as YAML.

---
title: My Document
summary: A brief description of my document.
authors:
    - Waylan Limberg
    - Tom Christie
date: 2018-07-10
some_url: https://example.com
---
This is the first paragraph of the document.

YAML is able to detect data types. Therefore, in the above example, the values
of title, summary and some_url are strings, the value of authors is a
list of strings and the value of date is a datetime.date object. Note that
the YAML keys are case sensitive and MkDocs expects keys to be all lowercase.
The top level of the YAML must be a collection of key/value pairs, which results
in a P
… (truncated)
```
</details>

<details><summary>Rank 2 — Writing your docs > Writing with Markdown > Meta-Data > MultiMarkdown Style Meta-Data (hybrid 0.415, cosine 0.499)</summary>

```text
Writing your docs > Writing with Markdown > Meta-Data > MultiMarkdown Style Meta-Data

MultiMarkdown style meta-data uses a format first introduced by the
MultiMarkdown project. The data consists of a series of keywords and values
defined at the beginning of a Markdown document, like this:

Title:   My Document
Summary: A brief description of my document.
Authors: Waylan Limberg
         Tom Christie
Date:    January 23, 2018
blank-value:
some_url: https://example.com

This is the first paragraph of the document.

The keywords are case-insensitive and may consist of letters, numbers,
underscores and dashes and must end with a colon. The values consist of anything
following the colon on the line and may even be blank.

If a line is indented by 4 or more spaces, that line is assumed to be an
additional line of the value for the previous keyword. A keyword may have as
many lines as desired. All lines are joined into a single string.

The first blank line ends all meta-data for the documen
… (truncated)
```
</details>

<details><summary>Rank 3 — Choosing your Theme > mkdocs (hybrid 0.394, cosine 0.563)</summary>

```text
Choosing your Theme > mkdocs (part 3/3)

. Default: 80 (p)

* search: Display the search modal. Default: 83 (s)

* navigation_depth: The maximum depth of the navigation tree in the
sidebar. Default: 2.

* locale{ #mkdocs-locale }: The locale (language/location) used to
build the theme. If your locale is not yet supported, it will fall back
to the default.

The following locales are supported by this theme:

* en: English (default)
* (see the list of existing directories mkdocs/themes/mkdocs/locales/*/)

See the guide on localizing your theme for more information.
```
</details>

<details><summary>Rank 4 — Configuration > Live Reloading > dev_addr (hybrid 0.383, cosine 0.547)</summary>

```text
Configuration > Live Reloading > dev_addr

Determines the address used when running mkdocs serve. Must be of the format
IP:PORT.

Allows a custom default to be set without the need to pass it through the
--dev-addr option every time the mkdocs serve command is called.

default: '127.0.0.1:8000'

See also: site_url.
```
</details>

## 3. Give me the copyright line for my mkdocs.yml with the current year.

**Needs:** Both tools

**Query sent to the vector DB:** `copyright`

| Rank | Hybrid | Cosine | Lexical | Heading | Source | Section |
|---:|---:|---:|---:|---:|---|---|
| 1 | 0.815 | 0.735 | 1.000 | 1.00 | `docs/user-guide/configuration.md` | Configuration > Project information > copyright |
| 2 | 0.438 | 0.626 | 0.000 | 0.00 | `docs/user-guide/writing-your-docs.md` | Writing your docs > Writing with Markdown > Internal links > Linking to images and media |
| 3 | 0.424 | 0.606 | 0.000 | 0.00 | `docs/user-guide/writing-your-docs.md` | Writing your docs > File layout |
| 4 | 0.418 | 0.598 | 0.000 | 0.00 | `docs/user-guide/choosing-your-theme.md` | Choosing your Theme > Third Party Themes |

<details><summary>Rank 1 — Configuration > Project information > copyright (hybrid 0.815, cosine 0.735)</summary>

```text
Configuration > Project information > copyright

Set the copyright information to be included in the documentation by the theme.

default: null
```
</details>

<details><summary>Rank 2 — Writing your docs > Writing with Markdown > Internal links > Linking to images and media (hybrid 0.438, cosine 0.626)</summary>

```text
Writing your docs > Writing with Markdown > Internal links > Linking to images and media

As well as the Markdown source files, you can also include other file types in
your documentation, which will be copied across when generating your
documentation site. These might include images and other media.

For example, if your project documentation needed to include a [GitHub Pages
CNAME file] and a PNG formatted screenshot image then your file layout might
look as follows:

mkdocs.yml
docs/
    CNAME
    index.md
    about.md
    license.md
    img/
        screenshot.png

To include images in your documentation source files, simply use any of the
regular Markdown image syntaxes:

Cupcake indexer is a snazzy new project for indexing small cakes.

![Screenshot](img/screenshot.png)

*Above: Cupcake indexer in progress*

Your image will now be embedded when you build the documentation, and should
also be previewed if you're working on the documentation with a Markdown editor.
```
</details>

<details><summary>Rank 3 — Writing your docs > File layout (hybrid 0.424, cosine 0.606)</summary>

```text
Writing your docs > File layout (part 2/2)

ed.md
    user-guide/configuration-options.md
    license.md

Source files inside nested directories will cause pages to be generated with
nested URLs, like so:

/
/user-guide/getting-started/
/user-guide/configuration-options/
/license/

Any files which are not identified as Markdown files (by their file extension)
within the documentation directory are copied by
MkDocs to the built site unaltered. See
how to link to images and media below for details.
```
</details>

<details><summary>Rank 4 — Choosing your Theme > Third Party Themes (hybrid 0.418, cosine 0.598)</summary>

```text
Choosing your Theme > Third Party Themes

A list of third party themes can be found at the community wiki page and the ranked catalog. If you have created your own, please add them there.

WARNING: Installing an MkDocs theme means installing a Python package and executing any code that the author has put in there. So, exercise the usual caution; there's no attempt at sandboxing.
```
</details>

## 4. Hi, what can you help me with?

**Needs:** No tool

**Query sent to the vector DB:** `Hi, what can you help me with?`

| Rank | Hybrid | Cosine | Lexical | Heading | Source | Section |
|---:|---:|---:|---:|---:|---|---|
| 1 | 0.465 | 0.576 | 0.413 | 0.00 | `docs/user-guide/choosing-your-theme.md` | Choosing your Theme > mkdocs |
| 2 | 0.441 | 0.523 | 0.000 | 0.50 | `docs/user-guide/choosing-your-theme.md` | Choosing your Theme > Third Party Themes |
| 3 | 0.441 | 0.541 | 0.413 | 0.00 | `docs/user-guide/configuration.md` | Configuration > Introduction |
| 4 | 0.427 | 0.521 | 0.413 | 0.00 | `docs/user-guide/deploying-your-docs.md` | Deploying your docs > GitHub Pages > Project Pages |

<details><summary>Rank 1 — Choosing your Theme > mkdocs (hybrid 0.465, cosine 0.576)</summary>

```text
Choosing your Theme > mkdocs (part 2/3)

Default: github_dark.

* hljs_languages: By default, highlight.js only supports 23 common
languages. List additional languages here to include support for them.

    theme:
      name: mkdocs
      highlightjs: true
      hljs_languages:
        - yaml
        - rust

* analytics: Defines configuration options for an analytics service.
Currently, only Google Analytics v4 is supported via the gtag option.

* gtag: To enable Google Analytics, set to a Google Analytics v4
tracking ID, which uses the G- format. See Google's documentation to
Set up Analytics for a website and/or app (GA4) or to
Upgrade to a Google Analytics 4 property.

        theme:
          name: mkdocs
          analytics:
            gtag: G-ABC123

When set to the default (null) Google Analytics is disabled for the
site.

* shortcuts: Defines keyboard shortcut keys.

    theme:
      name: mkdocs
      shortcuts:
        help: 191    # ?
        next: 78     # n
        previo
… (truncated)
```
</details>

<details><summary>Rank 2 — Choosing your Theme > Third Party Themes (hybrid 0.441, cosine 0.523)</summary>

```text
Choosing your Theme > Third Party Themes

A list of third party themes can be found at the community wiki page and the ranked catalog. If you have created your own, please add them there.

WARNING: Installing an MkDocs theme means installing a Python package and executing any code that the author has put in there. So, exercise the usual caution; there's no attempt at sandboxing.
```
</details>

<details><summary>Rank 3 — Configuration > Introduction (hybrid 0.441, cosine 0.541)</summary>

```text
Configuration > Introduction

Project settings are configured by default using a YAML configuration file in
the project directory named mkdocs.yml. You can specify another path for it
by using the -f/--config-file option (see mkdocs build --help).

At a minimum, this configuration file must contain the site_name. All other settings are optional.
```
</details>

<details><summary>Rank 4 — Deploying your docs > GitHub Pages > Project Pages (hybrid 0.427, cosine 0.521)</summary>

```text
Deploying your docs > GitHub Pages > Project Pages

Project Pages sites are simpler as the site files get deployed to a branch
within the project repository (gh-pages by default). After you checkout the
primary working branch (usually master) of the git repository where you
maintain the source documentation for your project, run the following command:

mkdocs gh-deploy

That's it! Behind the scenes, MkDocs will build your docs and use the
ghp-import tool to commit them to the gh-pages branch and push the
gh-pages branch to GitHub.

Use mkdocs gh-deploy --help to get a full list of options available for the
gh-deploy command.

Be aware that you will not be able to review the built site before it is pushed
to GitHub. Therefore, you may want to verify any changes you make to the docs
beforehand by using the build or serve commands and reviewing the built
files locally.

WARNING:
You should never edit files in your pages repository by hand if you're using
the gh-deploy command because you
… (truncated)
```
</details>

## 5. How do I deploy my site to GitHub Pages?

**Needs:** Docs only (extra)

**Query sent to the vector DB:** `deploy GitHub Pages`

| Rank | Hybrid | Cosine | Lexical | Heading | Source | Section |
|---:|---:|---:|---:|---:|---|---|
| 1 | 0.873 | 0.819 | 1.000 | 1.00 | `docs/user-guide/deploying-your-docs.md` | Deploying your docs > GitHub Pages > Project Pages |
| 2 | 0.867 | 0.810 | 1.000 | 1.00 | `docs/user-guide/deploying-your-docs.md` | Deploying your docs > GitHub Pages > Organization and User Pages |
| 3 | 0.837 | 0.767 | 1.000 | 1.00 | `docs/user-guide/deploying-your-docs.md` | Deploying your docs > GitHub Pages > Custom Domains |
| 4 | 0.793 | 0.801 | 0.551 | 1.00 | `docs/user-guide/deploying-your-docs.md` | Deploying your docs > GitHub Pages |

<details><summary>Rank 1 — Deploying your docs > GitHub Pages > Project Pages (hybrid 0.873, cosine 0.819)</summary>

```text
Deploying your docs > GitHub Pages > Project Pages

Project Pages sites are simpler as the site files get deployed to a branch
within the project repository (gh-pages by default). After you checkout the
primary working branch (usually master) of the git repository where you
maintain the source documentation for your project, run the following command:

mkdocs gh-deploy

That's it! Behind the scenes, MkDocs will build your docs and use the
ghp-import tool to commit them to the gh-pages branch and push the
gh-pages branch to GitHub.

Use mkdocs gh-deploy --help to get a full list of options available for the
gh-deploy command.

Be aware that you will not be able to review the built site before it is pushed
to GitHub. Therefore, you may want to verify any changes you make to the docs
beforehand by using the build or serve commands and reviewing the built
files locally.

WARNING:
You should never edit files in your pages repository by hand if you're using
the gh-deploy command because you
… (truncated)
```
</details>

<details><summary>Rank 2 — Deploying your docs > GitHub Pages > Organization and User Pages (hybrid 0.867, cosine 0.810)</summary>

```text
Deploying your docs > GitHub Pages > Organization and User Pages

User and Organization Pages sites are not tied to a specific project, and the
site files are deployed to the master branch in a dedicated repository named
with the GitHub account name. Therefore, you need working copies of two
repositories on our local system. For example, consider the following file
structure:

my-project/
    mkdocs.yml
    docs/
orgname.github.io/

After making and verifying updates to your project you need to change
directories to the orgname.github.io repository and call the
mkdocs gh-deploy command from there:

cd ../orgname.github.io/
mkdocs gh-deploy --config-file ../my-project/mkdocs.yml --remote-branch master

Note that you need to explicitly point to the mkdocs.yml configuration file as
it is no longer in the current working directory. You also need to inform the
deploy script to commit to the master branch. You may override the default
with the remote_branch configuration setting, but if you
… (truncated)
```
</details>

<details><summary>Rank 3 — Deploying your docs > GitHub Pages > Custom Domains (hybrid 0.837, cosine 0.767)</summary>

```text
Deploying your docs > GitHub Pages > Custom Domains

GitHub Pages includes support for using a Custom Domain for your site. In
addition to the steps documented by GitHub, you need to take one additional step
so that MkDocs will work with your custom domain. You need to add a CNAME file
to the root of your docs_dir. The file must contain a single bare domain or
subdomain on a single line (see MkDocs' own CNAME file as an example). You may
create the file manually, or use GitHub's web interface to set up the custom
domain (under Settings / Custom Domain). If you use the web interface, GitHub
will create the CNAME file for you and save it to the root of your "pages"
branch. So that the file does not get removed the next time you deploy, you need
to copy the file to your docs_dir. With the file properly included in your
docs_dir, MkDocs will include the file in your built site and push it to your
"pages" branch each time you run the gh-deploy command.

If you are having problems getting a
… (truncated)
```
</details>

<details><summary>Rank 4 — Deploying your docs > GitHub Pages (hybrid 0.793, cosine 0.801)</summary>

```text
Deploying your docs > GitHub Pages

If you host the source code for a project on GitHub, you can easily use
GitHub Pages to host the documentation for your project. There are two basic

Pages sites. They are nearly identical but have some important differences,
which require a different work flow when deploying.
```
</details>

## 6. Which theme setting enables the colour mode toggle?

**Needs:** Docs only (extra)

**Query sent to the vector DB:** `colour mode toggle`

| Rank | Hybrid | Cosine | Lexical | Heading | Source | Section |
|---:|---:|---:|---:|---:|---|---|
| 1 | 0.578 | 0.695 | 0.609 | 0.00 | `docs/user-guide/choosing-your-theme.md` | Choosing your Theme > mkdocs |
| 2 | 0.430 | 0.615 | 0.000 | 0.00 | `docs/user-guide/configuration.md` | Configuration > Formatting options > plugins > `enabled` option |
| 3 | 0.401 | 0.572 | 0.000 | 0.00 | `docs/user-guide/configuration.md` | Configuration > Formatting options > markdown_extensions |
| 4 | 0.399 | 0.570 | 0.000 | 0.00 | `docs/user-guide/localizing-your-theme.md` | Localizing Your Theme > Installation |

<details><summary>Rank 1 — Choosing your Theme > mkdocs (hybrid 0.578, cosine 0.695)</summary>

```text
Choosing your Theme > mkdocs (part 1/3)

The default theme, which was built as a custom Bootstrap theme, supports almost
every feature of MkDocs.

In addition to the default theme configuration options, the mkdocs theme
supports the following options:

* color_mode: Set the default color mode for the theme to one of light,
dark, or auto. The auto mode will switch to light or dark based on
the system configuration of the user's device. Default: light.

* user_color_mode_toggle: Enable a toggle menu in the navigation bar
which allows users to select their preferred color_mode (light, dark, auto)
from within the browser and save their preference for future page loads. The
default selection of the toggle menu on first page load is the value set to
color_mode. Default: false.

image: color mode toggle menu

* nav_style: Adjust the visual style of the top navigation bar. Set to
one of primary, dark or light. Default: primary. This option is
independent of the color_mode option and must be de
… (truncated)
```
</details>

<details><summary>Rank 2 — Configuration > Formatting options > plugins > `enabled` option (hybrid 0.430, cosine 0.615)</summary>

```text
Configuration > Formatting options > plugins > `enabled` option

NEW: New in MkDocs 1.6.

Each plugin has its own options keys. However MkDocs also ensures that each plugin has the enabled boolean option. This can be used to conditionally enable a particular plugin, as in the following example:

```yaml
plugins:
- search
- code-validator:
enabled: !ENV LINT, false
```

See: Environment variables
```
</details>

<details><summary>Rank 3 — Configuration > Formatting options > markdown_extensions (hybrid 0.401, cosine 0.572)</summary>

```text
Configuration > Formatting options > markdown_extensions (part 2/2)

nsion, then simply omit options
for that extension:

markdown_extensions:
  - smarty
  - toc:
      permalink: true
  - sane_lists

NOTE: Dynamic config values.

To dynamically configure the extensions, you can get the config values from environment variables or obtain paths of the currently rendered Markdown file or the overall MkDocs site.

In the above examples, each extension is a list item (starts with a -). As an
alternative, key/value pairs can be used instead. However, in that case an empty
value must be provided for extensions for which no options are defined.
Therefore, the last example above could also be defined as follows:

markdown_extensions:
  smarty: {}
  toc:
    permalink: true
  sane_lists: {}

This alternative syntax is required if you intend to override some options via
inheritance.

NOTE: More extensions.

The Python-Markdown documentation provides a list of extensions
which are available out-of
… (truncated)
```
</details>

<details><summary>Rank 4 — Localizing Your Theme > Installation (hybrid 0.399, cosine 0.570)</summary>

```text
Localizing Your Theme > Installation

For theme localization to work, you must use a theme which supports it and
enable i18n (internationalization) support by installing mkdocs[i18n]:

pip install 'mkdocs[i18n]'
```
</details>

## 7. Show me what the color mode toggle menu looks like.

**Needs:** Image / bonus

_No document hits (this question uses the image tool)._
