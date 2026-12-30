import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

// Makes `model: opus` in an agent file mean the newest Opus. omp alone runs the most recently used one.
export default function (pi: ExtensionAPI) {
	pi.on("before_subagent_spawn", ({ patterns }, ctx) => {
		const [family] = patterns;
		if (patterns.length !== 1 || !/^[a-z]+$/.test(family)) return;
		const version = new RegExp(`^claude-${family}-\\d+(-\\d{1,2})?$`);
		const [newest] = ctx.modelRegistry
			.getAvailable()
			.filter((m) => m.provider === "anthropic" && version.test(m.id))
			.sort((a, b) => b.id.localeCompare(a.id, "en", { numeric: true }));
		if (newest) return { model: `anthropic/${newest.id}` };
	});
}
