var dbRef = firebase.database().ref("motion_logs");

var motionCounter = 0;
var tableBody = document.getElementById("historyTable");

dbRef.on("child_added", function(snapshot) {
    var data = snapshot.val();

    // Update live status
    document.getElementById("status").innerText = data.status;
    document.getElementById("time").innerText = "Time: " + data.time;

    var statusEl = document.getElementById("status");

    if (data.status.includes("Motion")) {
        statusEl.className = "motion";
        motionCounter++;
    } else {
        statusEl.className = "no-motion";
    }

    // Update counter
    document.getElementById("motionCount").innerText = motionCounter;

    // Add to history table
    var row = `
        <tr>
            <td>${data.status}</td>
            <td>${data.confidence ? data.confidence.toFixed(4) : "-"}</td>
            <td>${data.time}</td>
        </tr>
    `;

    tableBody.innerHTML = row + tableBody.innerHTML;
});
