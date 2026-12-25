// MANAGED by EpiAwarePackageTools.scaffold — do not edit by hand.
// The standard DocumenterVitepress site config. The `REPLACE_ME_DOCUMENTER_*`
// markers are filled by DocumenterVitepress at build time from `make.jl`; the
// `mathjax-plugin` / `julia-repl-transformer` modules are written next to this
// file in the build directory by DocumenterVitepress.
import { defineConfig } from 'vitepress'
import { tabsMarkdownPlugin } from 'vitepress-plugin-tabs'
import { mathjaxPlugin } from './mathjax-plugin'
import { juliaReplTransformer } from './julia-repl-transformer'
import footnote from "markdown-it-footnote";
import fs from 'fs'
import path from 'path'

const mathjax = mathjaxPlugin()

function getBaseRepository(base: string): string {
  if (!base || base === '/') return '/';
  const parts = base.split('/').filter(Boolean);
  return parts.length > 0 ? `/${parts[0]}/` : '/';
}

const baseTemp = {
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS',// TODO: replace this in makedocs!
}

const navTemp = {
  nav: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
}

const nav = [
  ...navTemp.nav,
  {
    component: 'VersionPicker'
  }
]

// DocumenterVitepress writes every sidebar group with `collapsed: false`.
// Fold them all, at every depth, so the reader opens one section at a time.
// VitePress still opens a collapsed group that holds the current page.
function foldGroups(items: any[]): any[] {
  return items.map((item) =>
    item.items
      ? { ...item, collapsed: true, items: foldGroups(item.items) }
      : item
  )
}

function foldSidebar(sidebar: any): any {
  if (Array.isArray(sidebar)) return foldGroups(sidebar)
  return Object.fromEntries(
    Object.entries(sidebar).map(([path, value]: [string, any]) => [
      path,
      Array.isArray(value)
        ? foldGroups(value)
        : { ...value, items: foldGroups(value.items ?? []) },
    ])
  )
}

// https://vitepress.dev/reference/site-config
const config = defineConfig({
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS',// TODO: replace this in makedocs!
  title: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  description: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  lastUpdated: true,
  cleanUrls: true,
  outDir: 'REPLACE_ME_DOCUMENTER_VITEPRESS', // This is required for MarkdownVitepress to work correctly...
  // Safety net: Documenter's `warnonly = [:cross_references]` (docs/make.jl)
  // turns an unresolved `@ref` into a warning, not a build error, but it
  // still renders as a literal `./@ref` dead link. Ignore only that
  // pattern; every other dead link is still reported.
  ignoreDeadLinks: [
    /\/@ref(\b|$)/,
  ],
  head: [
    ['link', { rel: 'icon', href: 'REPLACE_ME_DOCUMENTER_VITEPRESS_FAVICON' }],
    ['script', {src: `${getBaseRepository(baseTemp.base)}versions.js`}],
    ['script', {src: `${baseTemp.base}siteinfo.js`}]
  ],

  markdown: {
    codeTransformers: [juliaReplTransformer()],
    config(md) {
      md.use(tabsMarkdownPlugin);
      md.use(footnote);
      mathjax.markdownConfig(md);
    },
    theme: {
      light: "github-light",
      dark: "github-dark"
    },
  },
  vite: {
    plugins: [
      mathjax.vitePlugin,
    ],
    define: {
      __DEPLOY_ABSPATH__: JSON.stringify('REPLACE_ME_DOCUMENTER_VITEPRESS_DEPLOY_ABSPATH'),
    },
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '../components')
      }
    },
    optimizeDeps: {
      exclude: [
        '@nolebase/vitepress-plugin-enhanced-readabilities/client',
        'vitepress',
        '@nolebase/ui',
      ],
    },
    ssr: {
      noExternal: [
        '@nolebase/vitepress-plugin-enhanced-readabilities',
        '@nolebase/ui',
      ],
    },
  },
  themeConfig: {
    outline: 'deep',
    logo: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    search: {
      provider: 'local',
      options: {
        detailedView: true
      }
    },
    nav,
    sidebar: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    sidebarDrawer: 'REPLACE_ME_DOCUMENTER_VITEPRESS_SIDEBAR_DRAWER',
    editLink: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    socialLinks: [
      { icon: 'github', link: 'https://github.com/EpiAware/CensoredDistributions.jl' }
    ],
    // Rendered as HTML: the standard DocumenterVitepress credit, preceded
    // by the EpiAware logo + org links when `ORG_BRANDING` is on in
    // docs/docs_config.jl, otherwise just the credit. The logo
    // resolves through the site `base` so a versioned deploy still finds it.
    footer: {
      message: `Made with <a href="https://luxdl.github.io/DocumenterVitepress.jl/dev/" target="_blank"><strong>DocumenterVitepress.jl</strong></a><br>`,
      copyright: `© Copyright ${new Date().getUTCFullYear()}.`
    }
  }
})

config.themeConfig!.sidebar = foldSidebar(config.themeConfig!.sidebar)

// A package that ships `docs/src/assets/logo-dark.svg` next to `logo.svg` gets
// the dark logo on a dark theme. DocumenterVitepress copies both files to
// `public/`, so their presence there decides. Without the dark file the single
// logo DocumenterVitepress set is left as it is.
const publicDir = path.resolve(__dirname, '../public')
if (
  fs.existsSync(path.join(publicDir, 'logo.svg')) &&
  fs.existsSync(path.join(publicDir, 'logo-dark.svg'))
) {
  config.themeConfig!.logo = {
    light: '/logo.svg',
    dark: '/logo-dark.svg',
    width: 24,
    height: 24
  }
}

export default config
