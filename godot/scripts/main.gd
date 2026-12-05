## Entry point. Arguments go after `--`:
##   godot --path godot                                   play (W A S D)
##   godot --path godot -- --seed 42                      play a given world
##   godot --path godot -- --server [--port 7777] [--host 127.0.0.1]
##   godot --path godot -- --selftest [--out DIR]
extends Node


func _args() -> Dictionary:
	var out := {}
	var argv := OS.get_cmdline_user_args()
	var i := 0
	while i < argv.size():
		var a: String = argv[i]
		if a.begins_with("--"):
			a = a.substr(2)
			if "=" in a:
				out[a.get_slice("=", 0)] = a.get_slice("=", 1)
			elif i + 1 < argv.size() and not argv[i + 1].begins_with("--"):
				out[a] = argv[i + 1]
				i += 1
			else:
				out[a] = true
		i += 1
	return out


func _ready() -> void:
	var args := _args()
	if args.has("server"):
		DisplayServer.window_set_title("FlashMind Godot server")
		Engine.max_fps = 0
		var s = load("res://scripts/server.gd").new()
		s.port = int(args.get("port", 7777))
		s.host = str(args.get("host", "127.0.0.1"))
		add_child(s)
	elif args.has("selftest"):
		var t = load("res://scripts/selftest.gd").new()
		if args.has("out"):
			t.out_dir = str(args["out"])
		add_child(t)
	else:
		DisplayServer.window_set_title("FlashMind")
		var p = load("res://scripts/play.gd").new()
		p.world_seed = int(args.get("seed", 0))
		add_child(p)
