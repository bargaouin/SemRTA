using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace SemRTAVirtual
{
    [Serializable] public class PointData { public float x; public float z; }
    [Serializable] public class StationData { public string id; public float x; public float z; }
    [Serializable] public class ZoneData { public string id; public float[] rect; }
    [Serializable] public class ContractData
    {
        public string goal, after; public string[] forbid; public float speed, near_speed;
    }
    [Serializable] public class SimulationState
    {
        public string mode, status, question, error, calibration, case_id, nonce;
        public double timestamp;
        public float time, height, ik_error, max_speed;
        public float[] tcp, person, joints, model_tcp;
        public PointData[] path, trail;
        public StationData[] stations;
        public ZoneData[] zones;
        public string[] hypotheses, forbidden, events, violations;
        public ContractData[] contracts;
        public bool missing;
    }
    [Serializable] public class Command
    {
        public string nonce, kind, case_id, text, method, audio_path, extractor;
    }

    /// <summary>Offline lab. Only local files and an optional Python child process.
    /// This assembly has no ABB, EGM, UDP, RWS, or physical execution mode.</summary>
    public sealed class SemRTAVirtualLab : MonoBehaviour
    {
        public GameObject gofaPrefab;
        public string pythonExecutable = "python3";
        public bool startBackendOnPlay = true;
        public bool runNegationExampleOnStart = true;
        private string root, exchange, backendMessage = "";
        private readonly object messageLock = new object();
        private Process backend;
        private SimulationState state;
        private Transform[] joints;
        private Transform flange;
        private GameObject robot, targetMarker, personMarker, modelMarker;
        private readonly Dictionary<string, GameObject> stations = new Dictionary<string, GameObject>();
        private readonly Dictionary<string, GameObject> zones = new Dictionary<string, GameObject>();
        private LineRenderer pathLine, trailLine;
        private string commandText = "Go to station D and do not enter bay four";
        private string method = "semrta";
        private bool useLlm, demoStarted, recording;
        private float nextRead;
        private AudioClip clip;
        private Vector2 scroll;
        private GUIStyle header, body, small;
        private Material robotMaterial, greenMaterial, amberMaterial;
        private static readonly Vector3[] Axes = {
            Vector3.forward, Vector3.up, Vector3.up,
            Vector3.right, Vector3.up, Vector3.right
        };

        void Awake()
        {
            Application.runInBackground = true;
            root = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
            exchange = Path.Combine(root, "Exchange");
            Directory.CreateDirectory(exchange);
            BuildLab();
            if (startBackendOnPlay) StartBackend();
        }

        private void BuildLab()
        {
            RenderSettings.ambientLight = new Color(.65f, .69f, .75f);
            GameObject lightObject = new GameObject("SemRTA light");
            Light light = lightObject.AddComponent<Light>();
            light.type = LightType.Directional; light.intensity = 1.15f;
            lightObject.transform.rotation = Quaternion.Euler(45, -25, 0);
            GameObject cameraObject = new GameObject("SemRTA camera");
            Camera camera = cameraObject.AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(.075f, .10f, .15f);
            camera.transform.position = new Vector3(1.13f, 1.12f, -.95f);
            camera.transform.LookAt(new Vector3(-.12f, .37f, .35f));
            camera.nearClipPlane = .01f; camera.farClipPlane = 12f;
            camera.rect = new Rect(.35f, 0, .65f, 1);
            robotMaterial = Material(new Color(.88f, .90f, .92f));
            greenMaterial = Material(new Color(.15f, .78f, .53f));
            amberMaterial = Material(new Color(.95f, .57f, .12f));
            Primitive("Floor", PrimitiveType.Cube, new Vector3(0, -.04f, .35f), new Vector3(1.7f, .05f, 1.5f), Material(new Color(.12f, .16f, .22f)));
            Primitive("Virtual work surface", PrimitiveType.Cube, new Vector3(.05f, .18f, .35f), new Vector3(.78f, .035f, .82f), Material(new Color(.26f, .32f, .40f)));
            if (gofaPrefab != null)
            {
                robot = Instantiate(gofaPrefab);
                robot.name = "GoFa - kinematic visualization only";
                robot.transform.position = new Vector3(-.42f, 0, .35f);
                // Root rotation and compensating local scales are kept from the source prefab.
                joints = new Transform[6];
                foreach (Transform child in robot.GetComponentsInChildren<Transform>(true))
                    for (int i = 0; i < 6; i++)
                        if (child.name == "Joint" + (i + 1)) joints[i] = child;
                for (int i = 0; i < 6; i++)
                    if (joints[i] == null) throw new InvalidOperationException("Source GoFa is missing Joint" + (i + 1));
                flange = joints[5];
                foreach (Renderer renderer in robot.GetComponentsInChildren<Renderer>()) renderer.sharedMaterial = robotMaterial;
            }
            else Debug.LogError("GoFa prefab reference is missing. Open Assets/Scenes/SemRTA_Virtual.unity.");
            targetMarker = Primitive("Filtered planar TCP", PrimitiveType.Sphere, new Vector3(-.15f, .48f, .35f), Vector3.one * .019f, Material(new Color(.12f, .70f, 1)));
            modelMarker = Primitive("GoFa kinematic tool point", PrimitiveType.Sphere, new Vector3(-.15f, .48f, .35f), Vector3.one * .012f, amberMaterial);
            personMarker = Primitive("Synthetic person marker", PrimitiveType.Capsule, new Vector3(-.12f, .31f, .57f), new Vector3(.045f, .12f, .045f), amberMaterial);
            pathLine = Line("Planned route", new Color(.15f, .75f, 1), .004f);
            trailLine = Line("Executed planar trace", new Color(.25f, 1, .65f), .002f);
            Label("SIMULATION ONLY - NO ROBOT CONNECTION", new Vector3(-.10f, .91f, .66f), .012f);
        }

        static Material Material(Color color)
        {
            Shader shader = Shader.Find("Standard");
            if (shader == null) shader = Shader.Find("Universal Render Pipeline/Lit");
            if (shader == null) shader = Shader.Find("Unlit/Color");
            Material result = new Material(shader); result.color = color;
            return result;
        }
        static GameObject Primitive(string name, PrimitiveType type, Vector3 position, Vector3 scale, Material material)
        {
            GameObject result = GameObject.CreatePrimitive(type);
            result.name = name; result.transform.position = position; result.transform.localScale = scale;
            result.GetComponent<Renderer>().sharedMaterial = material;
            Collider collider = result.GetComponent<Collider>();
            if (collider != null) Destroy(collider); // Kinematic experiment, not rigid-body dynamics.
            return result;
        }
        static LineRenderer Line(string name, Color color, float width)
        {
            LineRenderer line = new GameObject(name).AddComponent<LineRenderer>();
            line.sharedMaterial = new Material(Shader.Find("Sprites/Default"));
            line.startColor = line.endColor = color;
            line.startWidth = line.endWidth = width;
            line.useWorldSpace = true; line.positionCount = 0;
            return line;
        }
        static void Label(string text, Vector3 position, float size)
        {
            GameObject obj = new GameObject(text); obj.transform.position = position;
            TextMesh mesh = obj.AddComponent<TextMesh>(); mesh.text = text;
            mesh.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            obj.GetComponent<Renderer>().sharedMaterial = mesh.font.material;
            mesh.characterSize = size; mesh.fontSize = 48; mesh.anchor = TextAnchor.MiddleCenter;
            mesh.color = Color.white;
            mesh.transform.rotation = Quaternion.Euler(65, 0, 0);
        }

        void Update()
        {
            if (Time.realtimeSinceStartup < nextRead) return;
            nextRead = Time.realtimeSinceStartup + .033f;
            string path = Path.Combine(exchange, "state.json");
            try
            {
                if (File.Exists(path))
                {
                    SimulationState incoming = JsonUtility.FromJson<SimulationState>(File.ReadAllText(path));
                    if (incoming != null && incoming.mode == "VIRTUAL_ONLY")
                    {
                        state = incoming; ApplyState();
                        if (runNegationExampleOnStart && !demoStarted && state.status == "ready")
                        {
                            demoStarted = true; Send("run", "negation");
                        }
                    }
                }
            }
            catch (IOException) { } // Atomic replacements can briefly race a read on Windows.
            catch (Exception ex) { lock (messageLock) backendMessage = ex.Message; }
        }

        private void ApplyState()
        {
            if (state.tcp != null && state.tcp.Length == 2)
                targetMarker.transform.position = new Vector3(state.tcp[0], state.height, state.tcp[1]);
            if (state.person != null && state.person.Length == 2)
                personMarker.transform.position = new Vector3(state.person[0], .31f, state.person[1]);
            if (state.joints != null && state.joints.Length == 6 && joints != null)
            {
                for (int i = 0; i < 6; i++) joints[i].localRotation = Quaternion.AngleAxis(state.joints[i], Axes[i]);
                if (flange != null) modelMarker.transform.position = flange.TransformPoint(new Vector3(-55f, 0, 0));
            }
            if (state.stations != null)
                foreach (StationData station in state.stations)
                {
                    if (!stations.ContainsKey(station.id))
                    {
                        stations[station.id] = Primitive("Station " + station.id, PrimitiveType.Cylinder,
                            new Vector3(station.x, .208f, station.z), new Vector3(.035f, .004f, .035f), greenMaterial);
                        Label(station.id, new Vector3(station.x, .24f, station.z), .009f);
                    }
                    stations[station.id].transform.position = new Vector3(station.x, .208f, station.z);
                }
            if (state.zones != null)
                foreach (ZoneData zone in state.zones)
                {
                    if (zone.rect == null || zone.rect.Length != 4) continue;
                    if (!zones.ContainsKey(zone.id))
                    {
                        float[] r = zone.rect;
                        zones[zone.id] = Primitive(zone.id, PrimitiveType.Cube,
                            new Vector3((r[0]+r[2])/2, .206f, (r[1]+r[3])/2),
                            new Vector3(r[2]-r[0], .008f, r[3]-r[1]), Material(new Color(.35f,.38f,.45f)));
                        Label(zone.id, new Vector3((r[0]+r[2])/2, .23f, (r[1]+r[3])/2), .008f);
                    }
                    bool forbidden = state.forbidden != null && Array.IndexOf(state.forbidden, zone.id) >= 0;
                    zones[zone.id].GetComponent<Renderer>().sharedMaterial.color = forbidden ? new Color(.8f,.18f,.22f) : new Color(.35f,.38f,.45f);
                }
            DrawLine(pathLine, state.path, state.height);
            DrawLine(trailLine, state.trail, state.height + .002f);
        }
        static void DrawLine(LineRenderer line, PointData[] points, float height)
        {
            line.positionCount = points == null ? 0 : points.Length;
            if (points != null)
                for (int i = 0; i < points.Length; i++) line.SetPosition(i, new Vector3(points[i].x, height, points[i].z));
        }
        static string Quote(string s)
        {
            StringBuilder value = new StringBuilder("\"");
            int slashes = 0;
            foreach (char c in s)
            {
                if (c == '\\') { slashes++; continue; }
                if (c == '"') { value.Append('\\', slashes * 2 + 1); value.Append(c); }
                else { value.Append('\\', slashes); value.Append(c); }
                slashes = 0;
            }
            value.Append('\\', slashes * 2); value.Append('"');
            return value.ToString();
        }

        public void StartBackend()
        {
            if (backend != null && !backend.HasExited) return;
            if (backend != null) { backend.Dispose(); backend = null; }
            try
            {
                // Discard the previous child session's handshake before starting a new one.
                File.Delete(Path.Combine(exchange,"command.json"));
                File.Delete(Path.Combine(exchange,"state.json"));
                state = null; demoStarted = false;
                string interpreter = pythonExecutable;
                string venv = Path.Combine(root, ".venv", Application.platform == RuntimePlatform.WindowsEditor ? "Scripts/python.exe" : "bin/python");
                if (File.Exists(venv)) interpreter = venv;
                ProcessStartInfo info = new ProcessStartInfo();
                info.FileName = interpreter;
                info.Arguments = Quote(Path.Combine(root,"Backend","run.py")) + " serve --exchange " + Quote(exchange);
                info.WorkingDirectory = root; info.UseShellExecute = false; info.CreateNoWindow = true;
                info.RedirectStandardOutput = true; info.RedirectStandardError = true;
                backend = new Process(); backend.StartInfo = info;
                backend.OutputDataReceived += (sender,args) => { if (!string.IsNullOrEmpty(args.Data)) lock(messageLock) backendMessage = args.Data; };
                backend.ErrorDataReceived += (sender,args) => { if (!string.IsNullOrEmpty(args.Data)) lock(messageLock) backendMessage = args.Data; };
                backend.Start(); backend.BeginOutputReadLine(); backend.BeginErrorReadLine();
            }
            catch (Exception ex)
            {
                if (backend != null) { backend.Dispose(); backend = null; }
                lock (messageLock) backendMessage = "Backend start failed: " + ex.Message + ". Run setup first, or start Backend/run.py serve manually.";
                Debug.LogWarning(backendMessage);
            }
        }

        private void Send(string kind, string caseId = "", string text = "", string audioPath = "")
        {
            Command command = new Command {
                nonce = Guid.NewGuid().ToString("N"), kind = kind, case_id = caseId,
                text = text, audio_path = audioPath, method = method,
                extractor = useLlm ? "llm" : "grammar"
            };
            string target = Path.Combine(exchange, "command.json"), temporary = target + ".unitytmp";
            File.WriteAllText(temporary, JsonUtility.ToJson(command, true));
            // Replace atomically on an existing file; Move handles the first write.
            if (File.Exists(target)) File.Replace(temporary, target, null);
            else File.Move(temporary, target);
        }

        private void ToggleRecording()
        {
            if (!recording)
            {
                if (Microphone.devices.Length == 0) { backendMessage = "No microphone is available."; return; }
                clip = Microphone.Start(null, false, 12, 16000); recording = true;
                return;
            }
            int frames = Microphone.IsRecording(null) ? Microphone.GetPosition(null) : (clip != null ? clip.samples : 0);
            Microphone.End(null); recording = false;
            if (clip == null || frames <= 0) { backendMessage = "No audio frames recorded."; return; }
            float[] samples = new float[frames * clip.channels]; clip.GetData(samples, 0);
            string path = Path.Combine(exchange, "utterance.wav");
            using (BinaryWriter writer = new BinaryWriter(File.Open(path, FileMode.Create)))
            {
                int byteCount = frames * 2;
                writer.Write(Encoding.ASCII.GetBytes("RIFF")); writer.Write(36 + byteCount);
                writer.Write(Encoding.ASCII.GetBytes("WAVEfmt ")); writer.Write(16);
                writer.Write((short)1); writer.Write((short)1); writer.Write(clip.frequency);
                writer.Write(clip.frequency * 2); writer.Write((short)2); writer.Write((short)16);
                writer.Write(Encoding.ASCII.GetBytes("data")); writer.Write(byteCount);
                for (int i = 0; i < frames; i++)
                {
                    float value = 0;
                    for (int ch = 0; ch < clip.channels; ch++) value += samples[i * clip.channels + ch];
                    writer.Write((short)(Mathf.Clamp(value / clip.channels, -1, 1) * 32767));
                }
            }
            Send("audio", "", "", path);
        }

        void OnGUI()
        {
            if (header == null)
            {
                header = new GUIStyle(GUI.skin.label) { fontSize = 22, fontStyle = FontStyle.Bold, wordWrap = true };
                body = new GUIStyle(GUI.skin.label) { fontSize = 14, wordWrap = true };
                small = new GUIStyle(body) { fontSize = 12 };
            }
            float width = Mathf.Clamp(Screen.width * .35f, 320, 520);
            GUI.Box(new Rect(0,0,width,Screen.height), "");
            GUILayout.BeginArea(new Rect(14,12,width-28,Screen.height-24));
            scroll = GUILayout.BeginScrollView(scroll);
            GUILayout.Label("SemRTA / Virtual GoFa", header);
            GUILayout.Label("SIMULATION ONLY | gripper unused | no ABB connection", small);
            GUILayout.Space(8);
            if (state != null)
            {
                GUILayout.Label("Status: " + state.status + "   t=" + state.time.ToString("F1") + "s", body);
                double age = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()/1000.0 - state.timestamp;
                if (age > 2) GUILayout.Label("Backend state is stale. Restart the backend.", body);
                if (!string.IsNullOrEmpty(state.error)) GUILayout.Label(state.error, body);
                if (!string.IsNullOrEmpty(state.question)) GUILayout.Label(state.question, header);
                if (state.status == "clarify" && state.contracts != null && !state.missing)
                {
                    HashSet<string> choices = new HashSet<string>();
                    foreach (ContractData c in state.contracts)
                        if (!string.IsNullOrEmpty(c.goal)) choices.Add(c.goal);
                    if (choices.Count > 1)
                        foreach (string goal in choices)
                            if (GUILayout.Button("Confirm station " + goal)) Send("answer", "", goal);
                }
            }
            commandText = GUILayout.TextArea(commandText, GUILayout.MinHeight(48));
            if (GUILayout.Button("Run typed command (explicit interpretation)", GUILayout.Height(30))) Send("run", "", commandText);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Pause")) Send("pause");
            if (GUILayout.Button("Resume")) Send("resume");
            if (GUILayout.Button("Reset")) { demoStarted = true; Send("reset"); }
            GUILayout.EndHorizontal();
            GUILayout.Space(8); GUILayout.Label("Replay experiments (synthetic ASR alternatives)", body);
            ExampleButton("Dropped NOT: avoid bay 4", "negation");
            ExampleButton("B / D ambiguity: ask a question", "ambiguity");
            ExampleButton("Slow down near the person", "slow");
            ExampleButton("Wait until the person leaves bay 2", "temporal");
            ExampleButton("None of the readings match", "missing");
            ExampleButton("Unreachable constrained destination", "blocked");
            GUILayout.Space(6); GUILayout.Label("Comparison method (virtual only)", small);
            string[] methods = { "semrta", "one_best", "all_candidates", "collapse" };
            int selected = Array.IndexOf(methods, method);
            selected = GUILayout.SelectionGrid(Mathf.Max(0,selected),methods,2);
            method = methods[selected];
            GUILayout.Space(8);
            useLlm = GUILayout.Toggle(useLlm, "Use configured LLM extractor (optional)");
            if (GUILayout.Button(recording ? "Stop recording and interpret" : "Record microphone (optional model needed)")) ToggleRecording();
            if (GUILayout.Button("Start / restart Python backend")) StartBackend();
            if (state != null)
            {
                GUILayout.Space(10); GUILayout.Label("Retained interpretations", body);
                if (state.hypotheses != null) foreach (string h in state.hypotheses) GUILayout.Label("• " + h, small);
                if (state.contracts != null) foreach (ContractData c in state.contracts)
                    GUILayout.Label("→ " + c.goal + "; forbid " + string.Join(", ",c.forbid ?? new string[0]) + "; near cap " + c.near_speed.ToString("F3") + " m/s", small);
                GUILayout.Label(state.calibration ?? "", small);
                GUILayout.Label("Max planar speed: " + state.max_speed.ToString("F4") + " m/s", small);
                GUILayout.Label("Kinematic tool error: " + (state.ik_error*1000).ToString("F3") + " mm", small);
                GUILayout.Label("Intended-contract violations: " + string.Join(", ", state.violations ?? new string[0]), small);
                GUILayout.Label("Blue: filtered TCP | green: trace | orange: model TCP/person", small);
            }
            lock (messageLock) if (!string.IsNullOrEmpty(backendMessage)) GUILayout.Label(backendMessage, small);
            GUILayout.EndScrollView(); GUILayout.EndArea();
        }
        private void ExampleButton(string label, string id) { if (GUILayout.Button(label)) { demoStarted = true; Send("run", id); } }

        void OnDestroy()
        {
            if (recording) Microphone.End(null);
            // Only terminate the child process this component started.
            try { if (backend != null && !backend.HasExited) backend.Kill(); } catch (InvalidOperationException) { }
            if (backend != null) backend.Dispose();
        }
    }
}
