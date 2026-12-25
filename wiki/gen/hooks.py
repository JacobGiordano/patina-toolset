"""MkDocs hooks (listed in mkdocs.yml): the site is built from the repository as it is.

The handbook lives in wiki/. The reference pages stay in docs/ and patina/; every one that the nav names is added at its repository path, with the
pictures of docs/. Links are written as GitHub reads them, relative to the file: a link to a page or picture of the site leads there, a link to any
other file of the repository leads to it on GitHub. A link to nothing is left alone, so that ``mkdocs build --strict`` fails on it.
"""

import os
import posixpath
import re

from mkdocs.structure.files import File

IMAGES = (".png", ".jpg", ".svg", ".webp")
FENCE = re.compile(r"^\s*(```|~~~)")
LINK = re.compile(r"(!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\()([^()\s<>]+)((?:\s+\"[^\"]*\")?\))")

site_of: dict[str, str] = {}     # repository path -> site path
repo_of: dict[str, str] = {}
root = ""


def nav_paths(nav):
    if isinstance(nav, str):
        yield nav
    else:
        for item in nav.values() if isinstance(nav, dict) else nav:
            yield from nav_paths(item)


def on_files(files, config):
    global root
    site_of.clear()
    repo_of.clear()
    root = os.path.dirname(os.path.abspath(config.config_file_path))
    for f in list(files):
        f.edit_uri = f"wiki/{f.src_uri}"
        site_of[f.edit_uri] = f.src_uri
    extra = [p for p in nav_paths(config["nav"]) if files.get_file_from_path(p) is None and os.path.isfile(os.path.join(root, p))]
    for folder, _, names in os.walk(os.path.join(root, "docs")):
        extra += [posixpath.join(os.path.relpath(folder, root).replace(os.sep, "/"), n) for n in sorted(names) if n.lower().endswith(IMAGES)]
    for path in extra:
        f = File(path, root, config["site_dir"], config["use_directory_urls"])
        f.edit_uri = path
        files.append(f)
        site_of[path] = path
    repo_of.update({v: k for k, v in site_of.items()})
    return files


def target(link, repo_path, site_path, base):
    path, sep, anchor = link.partition("#")
    if not path or re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*:|//)", link):
        return link
    found = posixpath.normpath(posixpath.join(posixpath.dirname(repo_path), path))
    if found in site_of:
        return posixpath.relpath(site_of[found], posixpath.dirname(site_path) or ".") + sep + anchor
    full = os.path.join(root, found)
    if found.startswith("..") or not os.path.exists(full):
        return link
    return f"{base}/{'tree' if os.path.isdir(full) else 'blob'}/main/{found}{sep}{anchor}"


def on_page_markdown(markdown, page, config, files):
    site_path = page.file.src_uri
    repo_path = repo_of.get(site_path)
    out, fence = [], None
    for line in markdown.split("\n"):
        m = FENCE.match(line)
        if m and fence in (None, m.group(1)):
            fence = None if fence else m.group(1)
        elif fence is None and repo_path:
            line = LINK.sub(lambda k: k.group(1) + target(k.group(2), repo_path, site_path, config["repo_url"].rstrip("/")) + k.group(3), line)
        out.append(line)
    return "\n".join(out)
