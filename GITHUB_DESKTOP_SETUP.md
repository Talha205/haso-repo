# Publishing this repository with GitHub Desktop

No command line needed. Five minutes start to finish.

---

## Before you start

Unzip `haso-repo.zip` somewhere permanent — for example `C:\Users\<you>\Documents\haso-repo`.
Not inside your Downloads folder, since you will keep working in it.

You should see this at the top level:

```
haso-repo\
    README.md
    LICENSE
    requirements.txt
    .gitignore
    haso\
    experiments\
    data\
    results\
    figures\
```

If you only see one folder called `haso-repo` containing another `haso-repo`, go one level deeper — the folder with `README.md` in it is the one you want.

---

## Step 1 — Add it as a local repository

1. Open **GitHub Desktop**.
2. **File → Add local repository…**
3. Browse to your `haso-repo` folder and choose it.
4. GitHub Desktop will say *"This directory does not appear to be a Git repository"* with a link reading **"create a repository here"**. Click that link. This is expected — the folder is not yet under version control.
5. On the Create a Repository screen:
   - **Name:** `haso-conformal-sales-routing` (or any name you prefer — this becomes part of the URL)
   - **Description:** `Risk-controlled human-AI task allocation for AI sales agents using conformal prediction (ICACS'27)`
   - **Git ignore:** leave as **None** — the folder already has a `.gitignore`
   - **License:** leave as **None** — the folder already has an MIT `LICENSE`
6. Click **Create repository**.

> Leaving Git ignore and License as None matters. Picking them here would overwrite the files already in the folder.

---

## Step 2 — Check what will be uploaded

GitHub Desktop now lists the changed files on the left. You should see about 14 files ticked.

**Confirm the datasets are not among them.** `.gitignore` excludes `data/*.csv`, so `bank-additional-full.csv` and the Telco CSV must not appear in the list. If they do, stop and tell me — they have their own licence terms and should not be redistributed.

---

## Step 3 — Commit

At the bottom left:

- **Summary:** `HASO: risk-controlled human-AI task allocation (ICACS'27 paper 5780)`
- Leave the description blank
- Click **Commit to main**

---

## Step 4 — Publish

1. Click **Publish repository** at the top.
2. **Uncheck "Keep this code private"** — Reviewer 2 asked for public code, so a private repository would not satisfy the request.
3. Click **Publish repository**.

---

## Step 5 — Send me the URL

Open the repository on github.com (**Repository → View on GitHub**) and copy the address from the browser. It will look like:

```
https://github.com/<your-username>/haso-conformal-sales-routing
```

Send me that and I will put it into the camera-ready, replacing the current wording with:

> *Data and code availability:* Both datasets are public [13], [45]. The experimental code, per-fold results and figure scripts are available at `https://github.com/...`

---

## Making changes later

Edit files in the folder as normal. GitHub Desktop picks the changes up automatically — write a summary, **Commit to main**, then **Push origin**. No other steps.

---

## One decision to make first

The code in this repository implements your method exactly as the paper describes it, and reproduces the Telco tables closely, but it is a clean implementation rather than a copy of the scripts that produced your published figures.

If you still have those original scripts, the strongest option is to add them too — drop them into a new folder called `paper_runs\` before Step 3. Both sets then go up together, and readers can see exactly what generated the numbers. If you publish this version alone, the README already states plainly that the paper's exact figures came from your own runs.
