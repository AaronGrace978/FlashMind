## TCP server: one session (with its own offscreen renderer) per connection.
extends Node

const Session = preload("res://scripts/session.gd")

var host := "127.0.0.1"
var port := 7777
var _server := TCPServer.new()


func _ready() -> void:
	var err := _server.listen(port, host)
	if err != OK:
		printerr("FlashMind: cannot listen on %s:%d (error %d)" % [host, port, err])
		get_tree().quit(1)
		return
	print("FlashMind Godot server listening on %s:%d" % [host, port])


func _process(_delta: float) -> void:
	while _server.is_connection_available():
		var peer := _server.take_connection()
		peer.set_no_delay(true)
		var s := Session.new()
		s.peer = peer
		add_child(s)
		print("client connected (%d open)" % get_child_count())
