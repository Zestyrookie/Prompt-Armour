import "./PromptWorkspace.css";
import YourPrompt from "./SubComponents/YourPrompt/YourPrompt";

export default function PromptWorkspace({ onScan }) {
  return (
    <div className="prompt-workspace">
      <YourPrompt onScan={onScan} />
    </div>
  );
}
