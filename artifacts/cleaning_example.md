# Cleaning example

## Raw

```markdown
---
title: Deployment
---
## Deploying {: #deploy }

!!! note "Before you deploy"
    Run **`mkdocs build`** first, then see the [deploy guide](https://example.com/deploy).
    ![screenshot](../img/search.png)
    <br>**Tip:** the `gh-deploy` command pushes to GitHub Pages.

```yaml
site_name: My Project
copyright: Copyright &copy; 2026
```
```

## Cleaned

```text
Deploying

Note: Before you deploy
Run mkdocs build first, then see the deploy guide.
image: screenshot
Tip: the gh-deploy command pushes to GitHub Pages.

site_name: My Project
copyright: Copyright © 2026
```
