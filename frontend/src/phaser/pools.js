/**
 * Object pools for projectiles, animated VFX, floating damage numbers, and particles.
 * Eliminates runtime GC churn during intense 60 FPS battles.
 */

export class ProjectilePool {
  constructor(scene, maxSize = 48) {
    this.scene = scene
    this.pool = []
    this.activeMap = new Map()

    for (let i = 0; i < maxSize; i++) {
      const shadow = scene.add.ellipse(0, 0, 14, 7, 0x05080f, 0.45)
      shadow.setVisible(false).setDepth(39)

      const sprite = scene.add.sprite(0, 0, 'royale', 'proj_arrow')
      sprite.setVisible(false).setDepth(45)

      this.pool.push({ sprite, shadow, inUse: false, kind: null, lastX: 0, lastY: 0 })
    }
  }

  acquire(projId, kind) {
    if (this.activeMap.has(projId)) return this.activeMap.get(projId)
    const item = this.pool.find((p) => !p.inUse)
    if (!item) return null
    item.inUse = true
    item.kind = kind
    item.sprite.setVisible(true)
    item.shadow.setVisible(true)
    if (kind === 'fireball') {
      item.sprite.play('fireball_fly')
      item.sprite.setScale(0.95)
      item.shadow.setSize(22, 10)
    } else {
      item.sprite.stop()
      const texKey =
        kind === 'spear'
          ? 'proj_spear'
          : kind === 'tower_bolt_blue'
            ? 'proj_bolt_blue'
            : kind === 'tower_bolt_red'
              ? 'proj_bolt_red'
              : 'proj_arrow'
      item.sprite.setTexture('royale', texKey)
      item.sprite.setScale(0.85)
      item.shadow.setSize(12, 6)
    }
    this.activeMap.set(projId, item)
    return item
  }

  release(projId) {
    const item = this.activeMap.get(projId)
    if (!item) return
    item.inUse = false
    item.kind = null
    item.sprite.stop()
    item.sprite.setVisible(false)
    item.shadow.setVisible(false)
    this.activeMap.delete(projId)
  }

  releaseAll() {
    for (const pid of Array.from(this.activeMap.keys())) {
      this.release(pid)
    }
  }
}

export class EffectsPool {
  constructor(scene) {
    this.scene = scene

    // Pooled explosion animated sprites
    this.explosions = []
    for (let i = 0; i < 16; i++) {
      const s = scene.add.sprite(0, 0, 'royale', 'explosion_0').setVisible(false).setDepth(55)
      s.on('animationcomplete', () => s.setVisible(false))
      this.explosions.push(s)
    }

    // Pooled floating damage text
    this.dmgTexts = []
    for (let i = 0; i < 28; i++) {
      const t = scene.add
        .text(0, 0, '', {
          fontFamily: 'Segoe UI, sans-serif',
          fontSize: '13px',
          fontStyle: 'bold',
          color: '#ffd25a',
          stroke: '#0b0e16',
          strokeThickness: 3,
        })
        .setOrigin(0.5)
        .setVisible(false)
        .setDepth(65)
      this.dmgTexts.push(t)
    }

    // Pooled shockwave / cleave / spawn rings
    this.rings = []
    for (let i = 0; i < 24; i++) {
      const r = scene.add.circle(0, 0, 20).setStrokeStyle(3, 0xffaa33, 0.9).setFillStyle(0xffaa33, 0.14)
      r.setVisible(false).setDepth(42)
      this.rings.push(r)
    }

    // GPU-friendly Phaser particle emitters using soft atlas dot
    this.sparkEmitter = scene.add.particles(0, 0, 'royale', {
      frame: 'particle_soft',
      speed: { min: 35, max: 130 },
      scale: { start: 0.48, end: 0 },
      alpha: { start: 0.95, end: 0 },
      lifespan: { min: 180, max: 380 },
      blendMode: 'ADD',
      emitting: false,
    }).setDepth(58)

    this.dustEmitter = scene.add.particles(0, 0, 'royale', {
      frame: 'particle_soft',
      speed: { min: 10, max: 42 },
      scale: { start: 0.36, end: 0.05 },
      alpha: { start: 0.45, end: 0 },
      tint: [0xc2b280, 0x9aa396],
      lifespan: { min: 240, max: 450 },
      emitting: false,
    }).setDepth(22)

    this.smokeEmitter = scene.add.particles(0, 0, 'royale', {
      frame: 'particle_soft',
      speedY: { min: -36, max: -14 },
      speedX: { min: -14, max: 14 },
      scale: { start: 0.45, end: 1.0 },
      alpha: { start: 0.42, end: 0 },
      tint: [0x555b66, 0x333842],
      lifespan: { min: 450, max: 850 },
      emitting: false,
    }).setDepth(52)
  }

  spawnExplosion(x, y, radiusPx = 65, shakeCamera = true) {
    const spr = this.explosions.find((e) => !e.visible)
    if (spr) {
      spr.setPosition(x, y).setScale(Math.max(0.8, radiusPx / 42)).setVisible(true).play('explosion_anim')
    }
    this.sparkEmitter.setParticleTint([0xff8c24, 0xffd152, 0xff4520])
    this.sparkEmitter.explode(18, x, y)
    this.spawnRing(x, y, radiusPx, 0xff7b2e, 320)
    if (shakeCamera) {
      this.scene.cameras.main.shake(160, 0.006)
    }
  }

  spawnHitSparks(x, y, tint = 0xffd25a, count = 6) {
    this.sparkEmitter.setParticleTint(tint)
    this.sparkEmitter.explode(count, x, y)
  }

  spawnDust(x, y, count = 4) {
    this.dustEmitter.explode(count, x, y)
  }

  spawnTowerSmoke(x, y) {
    this.smokeEmitter.explode(1, x + (Math.random() - 0.5) * 18, y - 14)
  }

  spawnRing(x, y, maxRadius, color = 0x52d6ff, duration = 260) {
    const r = this.rings.find((item) => !item.visible)
    if (!r) return
    r.setPosition(x, y).setRadius(8).setStrokeStyle(3, color, 0.95).setFillStyle(color, 0.16).setAlpha(1).setVisible(true)
    this.scene.tweens.add({
      targets: r,
      radius: maxRadius,
      alpha: 0,
      duration,
      ease: 'Cubic.easeOut',
      onComplete: () => r.setVisible(false),
    })
  }

  spawnDamageNumber(x, y, amount, color = '#ffd25a') {
    if (amount < 1) return
    const txt = this.dmgTexts.find((t) => !t.visible)
    if (!txt) return
    txt
      .setPosition(x + (Math.random() - 0.5) * 12, y - 14)
      .setText(`-${Math.round(amount)}`)
      .setColor(color)
      .setAlpha(1)
      .setScale(1)
      .setVisible(true)
    this.scene.tweens.add({
      targets: txt,
      y: txt.y - 26,
      alpha: 0,
      scale: 1.15,
      duration: 620,
      ease: 'Cubic.easeOut',
      onComplete: () => txt.setVisible(false),
    })
  }
}
