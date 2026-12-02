# Publishing a release

The public repository, https://gitlab.com/seegma/seegma, holds one commit per release of this
repository, without its history. Its CI builds the website, published at
https://seegma.gitlab.io/seegma/. `make_public.py` makes each of those commits from a tag of this
repository: it leaves out the private files, drops the lab-only blocks of the Markdown pages,
replaces the addresses of the private repository by public ones, then searches what is left for
what must not go public. This folder is never copied to the public repository.

What is left out, replaced and searched for is set in [public.toml](public.toml). The public CI is
[public-gitlab-ci.yml](public-gitlab-ci.yml); it runs the same build as the `site` job here
(`docs/site/ci_build.sh`).

## Once

1. On gitlab.com, the group `seegma` (private until the first release) holds the project `seegma`,
   moved there from `nfaivre/seegma` (the old address keeps redirecting).
2. The group also holds the project `seegma.gitlab.io`, whose content is [root-site/](root-site/):
   its site is the address `seegma.gitlab.io`, and every path of it redirects to
   `seegma.gitlab.io/seegma/` (until the documentation is published, `/seegma/...` shows a "not
   published yet" page instead of redirecting again); its "Use unique domain" is unticked. To
   change it, edit `root-site/` here, then copy it into a clone of that project, commit
   and push:

   ```bash
   git clone git@gitlab.com:seegma/seegma.gitlab.io.git /tmp/root-site
   cp -R release/root-site/. /tmp/root-site/ && cd /tmp/root-site
   git add -A && git commit -m "..." && git push
   ```

3. Give Flore and anyone else who maintains releases a role in the group (Manage > Members).
4. Clone the project `seegma` in a folder kept for releases only:
   `git clone git@gitlab.com:seegma/seegma.git ~/seegma-public`.
5. Write the private terms file, `~/.config/seegma/private_terms.txt` (or set
   `SEEGMA_PRIVATE_TERMS` to another path), and never put it in git: one real subject code, patient
   name or other private word per line, `#` for comments. A release stops on any of them, and prints
   them masked.

## Each release

Run these in the `seegma` environment (Python 3.11), from the root of this repository.

1. Merge `dev` into `main`, set the version in `library/seegma/__init__.py` and `CITATION.cff`,
   then tag `main` as `v<version>` and push the tag.
2. Check the snapshot:

   ```bash
   python release/make_public.py v0.4.0
   ```

   Each `BLOCK` line stops the release. Fix it where it is (a server name in an example, a code in a
   test), or, when it is not private after all, adjust `public.toml`; then commit, move the tag and
   check again. Read the warnings: a page that names a file left out (`docs/server.md`) becomes a
   broken link on the public site, and the public pipeline fails on it.
3. Commit the release into the public clone, look at it, then push:

   ```bash
   python release/make_public.py v0.4.0 --public-repo ~/seegma-public
   git -C ~/seegma-public show --stat
   git -C ~/seegma-public push origin main v0.4.0
   ```

   `--push` does the last line itself. The public pipeline then builds and publishes the website.
4. At the first release only: once its pipeline has deployed the site, untick "Use unique domain"
   in the project `seegma` (Deploy > Pages > Domains & settings; the settings appear only after a
   first deployment), so that the site is served at `seegma.gitlab.io/seegma/`. Then make the group
   and its two projects public (Settings > General > Visibility, then Pages: Everyone), the group
   first.

`--out <folder>` keeps the cleaned tree for a look, with or without `--public-repo`.

## Contributions to the public repository

Apply a merge request of the public repository to `dev` here (`git am` on its patch, which GitLab
gives at `<merge request URL>.patch`), credit its author in `CHANGELOG.md`, and close the merge
request with a link to the release that carries it.
