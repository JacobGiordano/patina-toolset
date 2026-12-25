# Working with an AI agent

Patina is built for AI coding agents such as Claude Code, Codex and Cursor. You say what you want, or show a picture. The agent writes the recipe, looks at the render and improves it. You can watch and point at things.

## Open the folder

Open the `patina` folder in your agent. The files `AGENTS.md` and `CLAUDE.md` tell it how to work: it starts by reading `patina guide`, a one-page how-to. You need to do nothing else.

## Good requests

Say what it is, how large it is in real life, how old or worn, and what you want out.

> Make a mossy cobblestone street, 2 m across, and export it at 2K.

> Remake `textures/wall_old.png` in higher quality. Keep the bricks where they are.

> Painted steel for a ship's hull, faded blue, rust runs under the rivets. About 3 m across.

For an old texture, give the file and say what must not change ([Remaking a texture](Remaking-a-Texture.md)). For RTX Remix, give the 16 digit material key ([Exporting](Exporting.md)).

## Watching and pointing

In a second terminal:

```
uv run patina gui
```

The page follows the agent. You and the agent see the same thing: the agent uses the command `patina look`, which makes one picture of exactly what is in the file, in the light you set, along with what you changed and wrote.

- **Click a spot** and write about it: "this crack is too wide". The note stays at that place.
- Or write in the line under the picture.
- **Move a slider** or switch a layer off. It is written into the recipe and the agent is told.

![A note on a spot and the agent's answer](images/gui-talk.png)
*A note and an answer.*

The agent only reads your notes when it looks. The line under the picture says when it last did. If it has been a while, tell it in the chat: "look at the page". An agent can also wait for you, and then that line says it is waiting.

![A spot clicked, with the layers that lie there](images/gui-spot.png)
*Click a spot to see what it is before you write about it.*

## When the result is not right

- **Name one thing at a time**, and where: a note on the spot is clearer than words.
- **Compare.** Show it the original (`Compare with: original`) or ask it to compare before and after.
- **Ask it to look under low light**, or far away with the tile repeated.
- **Give it a picture** of what you have in mind.
- **Go back.** Click an earlier version in the strip and ask it to go on from there. It must read the file again first, which its instructions tell it to do.
- **Set it yourself.** Move the slider. If the agent writes the old value back, the page says so and offers to set it again.

## Agents without a terminal (MCP)

MCP is a way for chat apps to use outside tools. Patina has an MCP server with the same functions. Run `uv sync --extra mcp` first.

For Claude Code:

```
claude mcp add --transport stdio --scope project patina -- /path/to/patina/.venv/bin/patina-mcp --out /path/to/patina/out/mcp
```

For other apps (Claude Desktop, Cursor and so on), put this into their MCP settings file:

```json
{
  "mcpServers": {
    "patina": {
      "command": "/path/to/patina/.venv/bin/patina-mcp",
      "args": ["--out", "/path/to/patina/out/mcp"]
    }
  }
}
```

Use full paths. On Windows the program is `.venv\Scripts\patina-mcp.exe`. Add `"--device", "cpu"` to `args` if you have no graphics card. All tools: [docs/mcp.md](../docs/mcp.md).

## Safety

A shape file for [detailed meshes](Detailed-Meshes.md) (`.py`) is a program and runs with your rights. Never build one from someone you do not trust.
