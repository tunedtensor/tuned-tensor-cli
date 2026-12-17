import type { AgentMessage, AgentTool } from "@earendil-works/pi-agent-core";
import { toToolDeclaration } from "@earendil-works/pi-ai";
import { Type } from "typebox";

const groups = {
  create: ["prepare_create_local_spec"],
  edit: ["prepare_update_local_spec"],
  training: ["describe_pipeline", "inspect_training_source"],
  validation: ["validate_pipeline", "examine_hardware"],
  jobs: ["list_background_runs", "get_background_run", "get_system_usage", "prepare_background_run", "prepare_cancel_background_run"],
  downloads: ["prepare_download"],
  search: ["search_hugging_face", "inspect_hugging_face_dataset"],
  datasets: ["inspect_dataset_file", "prepare_dataset_split", "list_local_datasets", "inspect_local_dataset", "assess_local_dataset"],
  models: ["list_local_runs", "inspect_local_run", "prepare_activate_local_model", "prepare_rollback_local_model"],
  serving: ["get_local_service", "prepare_serve_local_model", "prepare_stop_local_service"],
  commands: ["prepare_tt_command"],
};
const core = ["get_local_spec", "prepare_pipeline_run", "lookup_tt_command"];
const frequent = ["prepare_update_local_spec", "prepare_download", "describe_pipeline", "list_local_runs", "prepare_tt_command"];

/** Pi owns execution and validation. Only the declarations in the model's view change. */
export function toolView(tools: AgentTool[], window: number) {
  if (window > 16384) return { tools, visible: tools, reset() {}, project: (messages: AgentMessage[]) => messages };
  const names = window < 12288 ? core : [...core, ...frequent];
  const initial = tools.filter(tool => names.includes(tool.name));
  const visible = [...initial];
  const parameters = Type.Object({ group: Type.Union(Object.keys(groups).map(key => Type.Literal(key))) }, { additionalProperties: false });
  const loader: AgentTool<typeof parameters> = {
    name: "load_tools",
    label: "Load related tools",
    description: "Call this to reveal hidden tools. Select a group such as edit for spec edits, models for run reports, or downloads to fetch data. Replaces the previous group.",
    parameters,
    async execute(_, { group }) {
      const selected = groups[group as keyof typeof groups];
      if (!Array.isArray(selected)) throw new Error("Unknown tool group.");
      const active = tools.filter(tool => names.includes(tool.name) || selected.includes(tool.name));
      visible.splice(0, visible.length, ...active, loader);
      const loaded = active.map(tool => tool.name).filter(name => selected.includes(name));
      return { content: [{ type: "text", text: JSON.stringify({ loaded }) }], details: { loaded } };
    },
  };
  visible.push(loader);
  return {
    tools: [...tools, loader], visible,
    reset() { visible.splice(0, visible.length, ...initial, loader); },
    project(messages: AgentMessage[]): AgentMessage[] {
      // The client removes historical system messages before each Pi turn.
      return messages.map(message => {
        if (message.role === "system") return { ...message, toolsAdded: visible.map(toToolDeclaration), toolsRemoved: undefined };
        // Proposals remain complete in the approval store and terminal. A large
        // duplicate of the proposed file can exhaust a small context window.
        if (message.role === "toolResult" && message.toolName.startsWith("prepare_")
          && !message.isError && message.details && typeof message.details === "object"
          && "actionId" in message.details && typeof message.details.actionId === "string"
          && JSON.stringify(message.content).length > (window < 12288 ? 900 : 1800)) {
          const text = JSON.stringify({ actionId: message.details.actionId, status: "pending user review", tool: message.toolName });
          return { ...message, content: [{ type: "text" as const, text }] };
        }
        return message;
      });
    },
  };
}
