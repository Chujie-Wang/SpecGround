# SpecGround Project Page

Static academic project page for **SpecGround: Agentic Visual Grounding via Dual-Graph Reasoning and Spectral Candidate Modeling**, built with pure vanilla HTML, CSS, and JavaScript (zero external CDN dependencies).

## Deploy to GitHub Pages (Anonymous or Standard Account)

1. Create a new public repository on your GitHub account, e.g. `SpecGround` (or `<username>.github.io` for a root site).
2. Upload/push all contents inside this `project_page/` folder (`index.html`, `style.css`, `script.js`, and `assets/`) to the `main` branch:
   ```bash
   cd project_page
   git init -b main
   git add .
   git commit -m "Initial SpecGround project page"
   git remote add origin https://github.com/<your-username>/SpecGround.git
   git push -u origin main
   ```
3. In the GitHub repository go to **Settings → Pages → Build and deployment**:
   - **Source**: `Deploy from a branch`
   - **Branch**: `main` / `/ (root)` → **Save**.
4. Wait ~1 minute; your page will be live at:
   `https://<your-username>.github.io/SpecGround/`

## Optional Customization
- **Paper / Code links**: Update the `href` attributes in `.resource-actions` in `index.html` once arXiv and code URLs are live.
- **Anonymous Review Mode**: If you need a double-blind version without author names/affiliations, add `class="author-block is-hidden"` to `<div class="author-block">` and remove the `#citation` section or anonymize the BibTeX `author` field.
