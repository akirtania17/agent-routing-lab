# How to push this to GitHub

The repo is already initialized and committed (one clean commit, authored as you).
You run the push yourself — that step needs your GitHub login, which is yours alone.

## 0. (optional) set your real identity on the commit

The commit currently uses a placeholder email. To make it your real GitHub identity:

```bash
cd agent-routing-lab
git config user.name  "Your Name"
git config user.email "your-github-email@users.noreply.github.com"
git commit --amend --reset-author --no-edit
```

(Use your GitHub *noreply* email — find it at GitHub → Settings → Emails — if you want
the commit to link to your profile without exposing a personal address.)

## 1A. Easiest: GitHub CLI

If you have the `gh` CLI installed and logged in (`gh auth login`):

```bash
cd agent-routing-lab
gh repo create agent-routing-lab --private --source=. --remote=origin --push
```

That creates the repo and pushes in one step. Drop `--private` (or use `--public`) as
you like.

## 1B. Manual: create the repo, then push

1. Create an empty repo on github.com named `agent-routing-lab` (no README/license —
   this repo already has them).
2. Then:

```bash
cd agent-routing-lab
git branch -M main
git remote add origin git@github.com:<your-username>/agent-routing-lab.git   # SSH
#   or HTTPS:  git remote add origin https://github.com/<your-username>/agent-routing-lab.git
git push -u origin main
```

If you use HTTPS, GitHub will prompt for a Personal Access Token (Settings → Developer
settings → Tokens) as the password.

## Done

`git log` will show the single commit authored by you. Nothing in the history or
metadata is attributed to anything else.
