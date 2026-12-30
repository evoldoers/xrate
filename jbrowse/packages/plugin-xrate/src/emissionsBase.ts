// Where the plugin's copy of the emission engine (dist/emissions/) is served
// from: next to the plugin, as dist/xrate/ and dist/fasttree/ are. This module
// is imported by the plugin's entry point, so it is bundled into
// jbrowse-plugin-xrate.js itself and import.meta.url is that file's URL, on
// the main thread and in JBrowse's RPC workers alike. The runner is bundled
// into a chunk of its own, so it is told this URL rather than working one out.
const base = new URL('./emissions/', import.meta.url).href

export function emissionsBaseUrl() {
  return base
}
