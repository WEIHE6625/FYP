// Show only the extra input required by the chosen advance mode.
const advanceMode = document.getElementById("simulation-advance-mode");
const customField = document.getElementById("simulation-custom-field");
const dateField = document.getElementById("simulation-date-field");

function updateAdvanceFields() {
    if (!advanceMode) return;

    for (const [field, mode] of [[customField, "custom"], [dateField, "date"]]) {
        const active = advanceMode.value === mode;
        field.hidden = !active;
        const input = field.querySelector("input");
        input.disabled = !active;
        input.required = active;
    }
}

if (advanceMode) {
    advanceMode.addEventListener("change", updateAdvanceFields);
    updateAdvanceFields();
}

// Reset requires a typed confirmation; undo explicitly discards later actions.
const historicalResetDialog = document.getElementById("simulation-reset-dialog");
if (historicalResetDialog) {
    document.getElementById("simulation-reset-open").addEventListener("click", () => historicalResetDialog.showModal());
    document.getElementById("simulation-reset-close").addEventListener("click", () => historicalResetDialog.close());
}

const undoForm = document.getElementById("simulation-undo-form");
if (undoForm) {
    undoForm.addEventListener("submit", event => {
        if (!window.confirm("Restore the state before the last advance? All later funding and decisions will be discarded. The simulation will be marked as exploratory.")) {
            event.preventDefault();
        }
    });
}
