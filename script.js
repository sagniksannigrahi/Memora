const video = document.getElementById("video");
const label = document.getElementById("label");

let faceMatcher;

// Start webcam
async function startCamera() {
    const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false
    });
    video.srcObject = stream;
}

// Load AI models
async function loadModels() {
    label.innerText = "Loading AI brain...";

    await faceapi.nets.tinyFaceDetector.loadFromUri("/models");
    await faceapi.nets.faceLandmark68Net.loadFromUri("/models");
    await faceapi.nets.faceRecognitionNet.loadFromUri("/models");

    label.innerText = "Loading memories...";
    await loadKnownFaces();

    label.innerText = "Memora ready ✓";
}

// Load saved people
async function loadKnownFaces() {

    const people = ["sagnik","aditya","shrey"]; // ADD NAMES HERE

    const labeledDescriptors = [];

    for (const name of people) {

        const img = await faceapi.fetchImage(`/faces/${name}.jpg`);

        const detection = await faceapi
            .detectSingleFace(img, new faceapi.TinyFaceDetectorOptions())
            .withFaceLandmarks()
            .withFaceDescriptor();

        if (!detection) {
            console.log("No face found in", name);
            continue;
        }

        labeledDescriptors.push(
            new faceapi.LabeledFaceDescriptors(name, [detection.descriptor])
        );
    }

    faceMatcher = new faceapi.FaceMatcher(labeledDescriptors, 0.5);
}

// Recognition loop
async function runRecognition() {

    setInterval(async () => {

        if (!faceMatcher) return;

        const detections = await faceapi
            .detectAllFaces(video, new faceapi.TinyFaceDetectorOptions())
            .withFaceLandmarks()
            .withFaceDescriptors();

        if (detections.length === 0) {
            label.innerText = "No one in front of me";
            return;
        }

        const bestMatch = faceMatcher.findBestMatch(detections[0].descriptor);

        if (bestMatch.label === "unknown")
            label.innerText = "I see someone new 👀";
        else
            label.innerText = `Hello ${bestMatch.label} 😊`;

    }, 700);
}

// Boot
async function run() {
    await startCamera();
    await loadModels();
    runRecognition();
}

run();
