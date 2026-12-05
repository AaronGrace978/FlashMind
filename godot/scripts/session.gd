## One client connection: reads line-delimited JSON requests, answers them in order.
## Each session has its own renderer, so several Python workers render in parallel.
## Protocol: see flashmind/godot_env.py.
extends Node

const WorldData = preload("res://scripts/world_data.gd")
const Renderer = preload("res://scripts/renderer.gd")
const PROTOCOL := 1

var peer: StreamPeerTCP
var renderer: Renderer
var _buf := PackedByteArray()
var _busy := false
var frames := 0


func _ready() -> void:
	renderer = Renderer.new()
	renderer.own_viewport = true
	add_child(renderer)


func _process(_delta: float) -> void:
	peer.poll()
	if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		queue_free()
		return
	var n := peer.get_available_bytes()
	if n > 0:
		var got := peer.get_partial_data(n)
		if got[0] == OK:
			_buf.append_array(got[1])
	if _busy:
		return
	var nl := _buf.find(10)
	if nl < 0:
		return
	var line := _buf.slice(0, nl).get_string_from_utf8()
	_buf = _buf.slice(nl + 1)
	_busy = true
	await _handle(line)
	_busy = false


func _reply(head: Dictionary, body := PackedByteArray()) -> void:
	head["bytes"] = body.size()
	var out := (JSON.stringify(head, "", false, true) + "\n").to_utf8_buffer()
	out.append_array(body)
	peer.put_data(out)


func _handle(line: String) -> void:
	var req = JSON.parse_string(line)
	if typeof(req) != TYPE_DICTIONARY:
		_reply({"ok": false, "error": "request is not a JSON object"})
		return
	var op := str(req.get("op", ""))
	if op == "hello":
		_reply({"ok": true, "protocol": PROTOCOL, "engine": "Godot " + Engine.get_version_info()["string"],
				"map": WorldData.MAP, "step": WorldData.STEP, "headings": WorldData.HEADINGS,
				"renderer": RenderingServer.get_current_rendering_method()})
		return
	if op == "bye":
		peer.disconnect_from_host()
		return
	if not (op in ["reset", "step", "render"]):
		_reply({"ok": false, "error": "unknown op '%s'" % op})
		return
	var res := int(req.get("res", 64))
	if res < 8 or res > 1024:
		_reply({"ok": false, "error": "res must be in 8..1024"})
		return
	var data: WorldData = WorldData.for_seed(int(req.get("seed", 0)))
	var pose: Array
	var collected := PackedByteArray()
	if op == "reset":
		pose = data.start_pose.duplicate()
		collected = data.start_collected.duplicate()
	else:
		var p = req.get("pose")
		if typeof(p) != TYPE_ARRAY or p.size() != 3:
			_reply({"ok": false, "error": "pose must be [x, y, heading]"})
			return
		pose = [float(p[0]), float(p[1]), posmod(int(p[2]), WorldData.HEADINGS)]
		collected.resize(data.gems.size())
		collected.fill(0)
		for i in req.get("collected", []):
			var k := int(i)
			if k >= 0 and k < collected.size():
				collected[k] = 1
	if op == "step":
		pose = data.step(pose, collected, int(req.get("action", 0)))
	var head := {"ok": true, "pose": pose, "n_gems": data.gems.size(),
			"collected": data.collected_list(collected)}
	var body := PackedByteArray()
	if bool(req.get("frame", true)):
		var img: Image = await renderer.render(data, pose, collected, res)
		body = img.get_data()
		frames += 1
	_reply(head, body)
