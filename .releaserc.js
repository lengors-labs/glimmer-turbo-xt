/**
 * semantic-release configuration for this repository.
 *
 * This pipeline turns gitmoji commits into versions, changelogs and GitHub
 * releases, and for this Python project bumps `[project].version` in
 * `pyproject.toml` and `uv.lock` before tagging — see the `plugins` array at
 * the bottom of this file.
 */

/**
 * Changelog sections, in the order they are rendered.
 *
 * `rules` lists the glyphs that belong to a section, spelled exactly as
 * `emoji-regex` extracts them from a commit subject — the same key
 * `semantic-release-gitmoji` uses to bucket commits. Two glyphs differ from the
 * spelling in `AGENTS.md` for that reason: 🚑 and ⚡ lose their variation
 * selector, and 👷 must be written 👷‍♂️ (node-emoji does not know the bare
 * codepoint, and the plugin silently drops any rule it cannot resolve).
 */
const SECTIONS = [
  { title: '💥 Breaking Changes', rules: ['💥'] },
  { title: '✨ New Features', rules: ['✨'] },
  { title: '🗑️ Deprecations', rules: ['🗑️'] },
  { title: '🐛 Bug Fixes', rules: ['🐛', '🚑', '🥅'] },
  { title: '🔒 Security', rules: ['🔒', '🔐'] },
  { title: '⚡ Performance', rules: ['⚡'] },
  { title: '♻️ Refactoring and Style', rules: ['♻️', '💄', '✏️'] },
  { title: '📦 Dependencies and Build', rules: ['➕', '➖', '⬆️', '⬇️', '📌', '👷‍♂️', '💚', '🍱', '📦'] },
  { title: '🔧 Configuration and Tooling', rules: ['🔧', '🔊', '🔇', '📱'] },
  { title: '🔥 Removals', rules: ['🔥'] },
]

/**
 * `releaseRules` for `semantic-release-gitmoji`, mapping the gitmoji table in
 * `AGENTS.md` onto release types. Keep the two in sync.
 */
const RELEASE_RULES = {
  major: ['💥'],
  minor: ['✨', '🗑️'],
  patch: [
    '🐛', '✏️', '🔒', '🔐', '🚑', '⚡', '♻️', '💄', '➕', '➖', '⬆️', '⬇️',
    '📌', '🔧', '👷‍♂️', '💚', '🍱', '📦', '🥅', '🔊', '🔇', '📱', '🔥',
  ],
}

/**
 * Changelog template replacing the plugin's default, which renders only the
 * five commit types `semantic-release-gitmoji` declares out of the box and
 * drops every other emoji silently. Here each section is rendered when it has
 * commits and omitted otherwise, so a release containing only 🔧 commits still
 * gets a body instead of a bare heading.
 */
const RELEASE_NOTES_TEMPLATE = `{{#if compareUrl}}
# [v{{nextRelease.version}}]({{compareUrl}}) ({{datetime "UTC:yyyy-mm-dd"}})
{{else}}
# v{{nextRelease.version}} ({{datetime "UTC:yyyy-mm-dd"}})
{{/if}}
{{#each (sections commits)}}
{{#if commits.length}}

## {{title}}

{{#each commits}}
- {{> commitTemplate}}
{{/each}}
{{/if}}
{{/each}}`

/**
 * Flatten the per-emoji commit buckets into ordered sections.
 *
 * @param {object} commits Map of emoji to commits, as given to the template.
 * @returns {object[]} One entry per section, including empty ones.
 */
function sections (commits = {}) {
  return SECTIONS.map(({ title, rules }) => ({
    title,
    commits: rules.flatMap((rule) => commits[rule] ?? []),
  }))
}

module.exports = {
  // `main` holds released code only; `rc` is the long-lived integration branch.
  // The `feat/**`, `bug/**` and `chore/**` entries exist so that a manual
  // dispatch publishes a preview from any of those branches. The `prerelease`
  // strings are templates: semantic-release renders them per matched branch,
  // which is what keeps each preview on its own identifier.
  branches: [
    'main',
    { name: 'rc', prerelease: 'rc' },
    { name: 'feat/**', channel: 'preview', prerelease: 'preview-${name.replace(/^feat\\//, "").replace(/\\//g, "-")}' },
    { name: 'bug/**', channel: 'preview', prerelease: 'preview-${name.replace(/^bug\\//, "").replace(/\\//g, "-")}' },
    { name: 'chore/**', channel: 'preview', prerelease: 'preview-${name.replace(/^chore\\//, "").replace(/\\//g, "-")}' },
  ],

  // Releases are tagged `v<version>`. `[project].version` in `pyproject.toml`
  // and `uv.lock` is bumped by the `prepare` step below before the release
  // commit and tag are created.
  tagFormat: 'v${version}',

  plugins: [
    ['semantic-release-gitmoji', {
      releaseRules: RELEASE_RULES,
      releaseNotes: {
        template: RELEASE_NOTES_TEMPLATE,
        helpers: { sections },
      },
    }],

    // Updates `[project].version` in `pyproject.toml` and the matching package
    // entry in `uv.lock` through `uv version`. The helper normalizes
    // semantic-release preview versions (`1.0.0-preview-feat-foo.1`) to the
    // PEP 440 local version `1.0.0+preview-feat-foo.1` (written by `uv` as
    // `1.0.0+preview.feat.foo.1`), since the semver preview form is not PEP
    // 440; `rc` versions are already PEP 440 and `uv` normalizes
    // `1.2.3-rc.1` to `1.2.3rc1` itself.
    ['@semantic-release/exec', {
      prepareCmd: 'bash .github/scripts/update-python-version.sh "${nextRelease.version}"',
    }],

    // Commits the preceding `prepare` step's files through the GitHub API and
    // moves local HEAD so the release tag includes the bump. Do not use
    // `@semantic-release/git`: local commits cannot obtain GitHub's API-side
    // signature. Never pass an author or committer (including GIT_AUTHOR_* /
    // GIT_COMMITTER_* overrides); the App token implies the identity for
    // GitHub to sign the commit.
    ['@jno21/semantic-release-github-commit', {
      files: ['pyproject.toml', 'uv.lock'],
      commitMessage: '🔖 Update `pyproject.toml` to `${nextRelease.version}` [skip ci]',
    }],

    // Publishes the GitHub release and pushes the tags. The notes generated
    // above become the release body, which is why no `CHANGELOG.md` is written:
    // the release body already carries the same content.
    '@semantic-release/github',
  ],
}
