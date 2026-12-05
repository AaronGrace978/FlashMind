// FlashMind sky: haze-to-zenith gradient, a sun disc with glow, and soft clouds.
// No TIME: the sky is static, so the same pose always renders the same frame.
shader_type sky;

uniform vec3 zenith : source_color = vec3(0.20, 0.43, 0.85);
uniform vec3 haze : source_color = vec3(0.72, 0.82, 0.93);
uniform vec3 sun_tint : source_color = vec3(1.0, 0.95, 0.84);
uniform vec2 cloud_offset = vec2(0.0);

float hash(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
			mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}

float fbm(vec2 p) {
	float v = 0.0;
	float a = 0.5;
	for (int i = 0; i < 5; i++) {
		v += a * noise(p);
		p = p * 2.03 + vec2(1.7, 9.2);
		a *= 0.5;
	}
	return v;
}

void sky() {
	vec3 d = EYEDIR;
	float el = clamp(d.y, 0.0, 1.0);
	vec3 sun_dir = LIGHT0_DIRECTION;
	float to_sun = max(dot(d, sun_dir), 0.0);
	vec3 h = mix(haze, sun_tint, 0.35 * pow(to_sun, 4.0));
	vec3 col = mix(h, zenith, pow(clamp(el / 0.75, 0.0, 1.0), 0.6));
	if (d.y < 0.0) {
		col = h * 0.92;
	}
	vec2 uv = d.xz / (d.y + 0.12) * 1.4 + cloud_offset;
	float dens = fbm(uv);
	float c = smoothstep(0.46, 0.74, dens) * smoothstep(0.0, 0.18, d.y);
	vec3 cloud = mix(vec3(0.97, 0.98, 1.0), vec3(0.70, 0.76, 0.86), smoothstep(0.6, 0.9, dens));   // shaded bellies
	cloud = mix(cloud, sun_tint, 0.5 * pow(to_sun, 3.0));
	col = mix(col, cloud, c * 0.9);
	col += sun_tint * (step(0.9993, to_sun) * 6.0 + pow(to_sun, 600.0) * 2.0 + pow(to_sun, 12.0) * 0.18) * (1.0 - c * 0.8);
	COLOR = col;
}
