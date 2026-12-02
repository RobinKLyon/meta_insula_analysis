-- The pages of docs/ link to one another by relative path, as they read on gricad. On the website:
--   * a link to a page the site renders stays as it is (Quarto turns .md into .html);
--   * CHANGELOG.md and the example report point to their copies on the site;
--   * any other file of the repository (the server pages, the scripts, the folders outside docs/)
--     points to its page on gricad, on main;
--   * the blocks between <!-- site:skip --> and <!-- /site:skip --> are left out (lab-only notes);
--   * the overview page of each part opens with its diagram from docs/slides/.

local REPO = "https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma/-/"
local BRANCH = "main"

-- the pages rendered, as paths from the root of the repository (keep in step with _quarto.yml)
local RENDERED_DIRS = { "docs/localisation/", "docs/preprocessing/", "docs/analysis/" }
local RENDERED_FILES = { ["docs/README.md"] = true, ["docs/install.md"] = true, ["docs/first_run.md"] = true,
  ["docs/cli.md"] = true }
local NOT_RENDERED = {
  ["docs/localisation/technical_details.md"] = true,
  ["docs/preprocessing/technical_details.md"] = true,
  ["docs/analysis/technical_details.md"] = true,
}
-- files outside docs/ that the site has its own copy of (path from the root of the repository ->
-- path on the site, from docs/)
local ON_SITE = {
  ["CHANGELOG.md"] = "site/changelog.qmd",
  ["tutorial/tutorial_report.html"] = "tutorial_report.html",
}
-- pages written for the site that include a file of the repository (path from docs/ -> folder of
-- the included file, from the root of the repository): its links are written from that folder
local INCLUDES = {
  ["site/changelog.qmd"] = "",
}
local DIAGRAMS = {
  ["localisation/README.md"] = { "slides/seegma_localisation.svg", "The localisation, from CT and T1 to the anatomy file" },
  ["preprocessing/README.md"] = { "slides/seegma_preprocessing.svg", "The preprocessing steps, from the raw recording to BIDS and epochs" },
  ["analysis/README.md"] = { "slides/seegma_library.svg", "The analysis library and its subpackages" },
}

local function split_path(p)
  local parts = {}
  for part in p:gmatch("[^/]+") do
    if part == ".." then
      table.remove(parts)
    elseif part ~= "." then
      table.insert(parts, part)
    end
  end
  return parts
end

-- the current page, as a path from docs/ (e.g. "analysis/fir.md")
local function current_page()
  local file = quarto.doc.input_file
  local root = quarto.project.directory
  if file:sub(1, #root) == root then
    file = file:sub(#root + 2)
  end
  return file
end

local function is_rendered(repo_path)
  if RENDERED_FILES[repo_path] then return true end
  if NOT_RENDERED[repo_path] or not repo_path:match("%.md$") then return false end
  for _, dir in ipairs(RENDERED_DIRS) do
    local rest = repo_path:sub(#dir + 1)
    if repo_path:sub(1, #dir) == dir and not rest:find("/") then return true end
  end
  return false
end

local page = current_page()
local page_dir = page:match("(.*/)") or ""
local depth = select(2, page_dir:gsub("/", ""))
local to_root = string.rep("../", depth) -- from the current page to docs/

function Link(el)
  -- the pages written for the site (index, reference) link as the site is laid out
  local base = INCLUDES[page]
  if page:match("%.qmd$") and not base then
    return nil
  end
  local target = el.target
  if target:match("^%a[%w+.-]*:") or target:match("^#") or target == "" then
    return nil
  end
  local path, anchor = target:match("^([^#]*)(#?.*)$")
  local repo_path = table.concat(split_path((base or ("docs/" .. page_dir)) .. path), "/")
  local from_docs = repo_path:match("^docs/(.*)$")
  if is_rendered(repo_path) then
    if base then
      el.target = to_root .. from_docs .. anchor
      return el
    end
    return nil
  end
  local site_copy = ON_SITE[repo_path]
  if site_copy then
    el.target = to_root .. site_copy .. anchor
    return el
  end
  if from_docs and from_docs:match("^slides/.*%.svg$") then
    return nil
  end
  local kind = repo_path:match("%.[%w]+$") and "blob/" or "tree/"
  el.target = REPO .. kind .. BRANCH .. "/" .. repo_path .. anchor
  return el
end

local function drop_skipped(blocks)
  local kept, skipping = pandoc.List(), false
  for _, block in ipairs(blocks) do
    local raw = block.t == "RawBlock" and block.format == "html" and block.text or ""
    if raw:match("^%s*<!%-%-%s*site:skip%s*%-%->%s*$") then
      skipping = true
    elseif raw:match("^%s*<!%-%-%s*/site:skip%s*%-%->%s*$") then
      skipping = false
    elseif not skipping then
      kept:insert(block)
    end
  end
  return kept
end

function Pandoc(doc)
  doc.blocks = drop_skipped(doc.blocks)
  -- the page's opening H1 becomes its title, which names the browser tab (Quarto would use the
  -- file name, "readme")
  local first = doc.blocks[1]
  if first and first.t == "Header" and first.level == 1 then
    doc.meta.title = first.content
    doc.meta.pagetitle = pandoc.utils.stringify(first)
    doc.blocks:remove(1)
  end
  local diagram = DIAGRAMS[page]
  if diagram then
    local fig = pandoc.Para({ pandoc.Image({ pandoc.Str(diagram[2]) }, to_root .. diagram[1], "",
      { class = "part-diagram" }) })
    -- after the opening paragraph of the page, before its first section
    local at = 1
    for i, block in ipairs(doc.blocks) do
      if block.t == "Header" and block.level <= 2 and i > 1 then at = i; break end
    end
    doc.blocks:insert(at, fig)
  end
  return doc
end

-- two passes: the links first, then the skipped blocks and the diagram
return {
  { Link = Link },
  { Pandoc = Pandoc },
}
