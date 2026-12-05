import Phaser from 'phaser'
import { EffectsPool, ProjectilePool } from './pools.js'

const ARENA_W = 18.0
const ARENA_H = 32.0
const TILE_PX = 26
export const SCENE_W = ARENA_W * TILE_PX // 468
export const SCENE_H = ARENA_H * TILE_PX // 832

const TROOP_CARDS = [
  'knight',
  'archers',
  'giant',
  'skeleton_squad',
  'iron_sentinel',
  'spear_raiders',
  'cyclone_warden',
]

export class BattleScene extends Phaser.Scene {
  constructor() {
    super({ key: 'BattleScene' })
    this.latestState = null
    this.selectedCard = null
    this.onDeploy = null
    this.onFps = null

    this.troops = new Map() // entity_id -> troop wrapper
    this.towers = new Map() // tower_id -> tower wrapper
    this.prevProjectiles = new Map() // proj_id -> { x, y, kind }
    this.prevEffectsKey = new Set()
    this.smokeAccum = 0
    this.fpsAccum = 0
    this.hoverWorld = null
  }

  preload() {
    this.load.atlas('royale', '/assets/royale_atlas.png', '/assets/royale_atlas.json')
    this.load.image('river_water', '/assets/river_water.png')
  }

  create() {
    this._registerAnimations()
    this._buildBattlefieldTerrain()
    this._buildRiverAndBridges()
    this._buildTowers()

    this.projPool = new ProjectilePool(this, 48)
    this.fxPool = new EffectsPool(this)

    // Deployment zone overlay & hover reticle
    this.deployZoneGfx = this.add.graphics().setDepth(18)
    this.hoverGfx = this.add.graphics().setDepth(48)

    this.input.on('pointermove', (ptr) => {
      if (ptr.x >= 0 && ptr.x <= SCENE_W && ptr.y >= 0 && ptr.y <= SCENE_H) {
        this.hoverWorld = { x: ptr.x / TILE_PX, y: ptr.y / TILE_PX }
      } else {
        this.hoverWorld = null
      }
    })
    this.input.on('pointerout', () => {
      this.hoverWorld = null
    })
    this.input.on('pointerdown', (ptr) => {
      if (ptr.leftButtonDown() && this.onDeploy && this.latestState?.active && this.latestState?.mode !== 'ai_vs_ai') {
        const wx = Phaser.Math.Clamp(ptr.x / TILE_PX, 0.4, ARENA_W - 0.4)
        const wy = Phaser.Math.Clamp(ptr.y / TILE_PX, 0.4, ARENA_H - 0.4)
        this.onDeploy(wx, wy)
      }
    })
  }

  _registerAnimations() {
    const stateCounts = {
      idle: { count: 4, fps: 6, repeat: -1 },
      walk: { count: 6, fps: 12, repeat: -1 },
      attack: { count: 5, fps: 13, repeat: 0 },
      hit: { count: 2, fps: 12, repeat: 0 },
      death: { count: 5, fps: 12, repeat: 0 },
    }
    for (const cid of TROOP_CARDS) {
      for (const team of ['blue', 'red']) {
        for (const [st, cfg] of Object.entries(stateCounts)) {
          const key = `${cid}_${team}_${st}`
          if (!this.anims.exists(key)) {
            const frames = Array.from({ length: cfg.count }, (_, i) => ({
              key: 'royale',
              frame: `${cid}_${team}_${st}_${i}`,
            }))
            this.anims.create({ key, frames, frameRate: cfg.fps, repeat: cfg.repeat })
          }
        }
      }
    }
    if (!this.anims.exists('fireball_fly')) {
      this.anims.create({
        key: 'fireball_fly',
        frames: Array.from({ length: 4 }, (_, i) => ({ key: 'royale', frame: `fireball_fly_${i}` })),
        frameRate: 16,
        repeat: -1,
      })
    }
    if (!this.anims.exists('explosion_anim')) {
      this.anims.create({
        key: 'explosion_anim',
        frames: Array.from({ length: 8 }, (_, i) => ({ key: 'royale', frame: `explosion_${i}` })),
        frameRate: 20,
        repeat: 0,
      })
    }
  }

  _buildBattlefieldTerrain() {
    const g = this.add.graphics().setDepth(1)

    // Lush alternating checkerboard grass with top/bottom territorial hues
    for (let gy = 0; gy < 32; gy++) {
      for (let gx = 0; gx < 18; gx++) {
        const isTop = gy < 15
        const even = (gx + gy) % 2 === 0
        let col = isTop ? (even ? 0x2c6438 : 0x316d3f) : (even ? 0x357844 : 0x3b834b)
        const onLane = Math.abs(gx + 0.5 - 3.5) <= 0.9 || Math.abs(gx + 0.5 - 14.5) <= 0.9
        if (onLane) {
          col = even ? 0x4b7e48 : 0x52884f
        }
        g.fillStyle(col, 1)
        g.fillRect(gx * TILE_PX, gy * TILE_PX, TILE_PX + 1, TILE_PX + 1)
      }
    }

    // Cobblestone lane markers & tower courtyard pads
    g.fillStyle(0x7c745c, 0.36)
    g.fillRoundedRect(3.5 * TILE_PX - 14, 6.5 * TILE_PX, 28, 19 * TILE_PX, 8)
    g.fillRoundedRect(14.5 * TILE_PX - 14, 6.5 * TILE_PX, 28, 19 * TILE_PX, 8)

    // Tower stone plinths
    const pads = [
      [3.5, 6.5, 22], [14.5, 6.5, 22], [9.0, 2.5, 30],
      [3.5, 25.5, 22], [14.5, 25.5, 22], [9.0, 29.5, 30],
    ]
    for (const [tx, ty, r] of pads) {
      g.fillStyle(0x4a5262, 0.55)
      g.fillRoundedRect(tx * TILE_PX - r - 6, ty * TILE_PX - r - 4, (r + 6) * 2, (r + 6) * 2, 10)
      g.lineStyle(2, 0x262c38, 0.7)
      g.strokeRoundedRect(tx * TILE_PX - r - 6, ty * TILE_PX - r - 4, (r + 6) * 2, (r + 6) * 2, 10)
    }

    // Stone perimeter border & corner environment props
    g.lineStyle(6, 0x363e4d, 1)
    g.strokeRect(3, 3, SCENE_W - 6, SCENE_H - 6)

    const treeCoords = [[12, 16], [SCENE_W - 14, 16], [12, SCENE_H - 18], [SCENE_W - 14, SCENE_H - 18], [10, 320], [SCENE_W - 10, 512]]
    for (const [tx, ty] of treeCoords) {
      this.add.image(tx, ty, 'royale', 'env_tree').setScale(0.65).setDepth(35)
    }

    // Corner torches with warm pulsing glow
    this.torches = []
    for (const [tx, ty] of [[24, 38], [SCENE_W - 24, 38], [24, SCENE_H - 38], [SCENE_W - 24, SCENE_H - 38]]) {
      const glow = this.add.circle(tx, ty, 24, 0xff9a30, 0.22).setDepth(4).setBlendMode(Phaser.BlendModes.ADD)
      const core = this.add.circle(tx, ty, 5, 0xffdc64, 0.9).setDepth(36)
      this.torches.push({ glow, core })
    }
  }

  _buildRiverAndBridges() {
    const ry = 15.0 * TILE_PX
    const rh = 2.0 * TILE_PX

    // Bank shadow & stone edges
    const bankGfx = this.add.graphics().setDepth(4)
    bankGfx.fillStyle(0x163822, 0.75)
    bankGfx.fillRect(0, ry - 4, SCENE_W, rh + 8)

    // Primary flowing water TileSprite
    this.riverTile = this.add.tileSprite(SCENE_W / 2, ry + rh / 2, SCENE_W, rh, 'river_water').setDepth(5)
    // Secondary specular caustic shimmer layer
    this.riverShimmer = this.add.tileSprite(SCENE_W / 2, ry + rh / 2, SCENE_W, rh, 'river_water').setDepth(6).setAlpha(0.35).setBlendMode(Phaser.BlendModes.ADD)

    // Bank water highlights
    bankGfx.lineStyle(2, 0x8ad8ff, 0.45)
    bankGfx.lineBetween(0, ry + 1, SCENE_W, ry + 1)
    bankGfx.lineBetween(0, ry + rh - 1, SCENE_W, ry + rh - 1)

    // Left & Right bridges
    for (const bx of [3.5, 14.5]) {
      this.add.ellipse(bx * TILE_PX + 2, (16.0 * TILE_PX) + 6, 58, 60, 0x05080f, 0.35).setDepth(7)
      this.add.image(bx * TILE_PX, 16.0 * TILE_PX, 'royale', 'bridge_wood').setDisplaySize(2.2 * TILE_PX, 2.35 * TILE_PX).setDepth(8)
    }
  }

  _buildTowers() {
    const defs = [
      { id: 'p0_left_princess', team: 'blue', role: 'princess', x: 3.5, y: 25.5, r: 1.25 },
      { id: 'p0_right_princess', team: 'blue', role: 'princess', x: 14.5, y: 25.5, r: 1.25 },
      { id: 'p0_king', team: 'blue', role: 'king', x: 9.0, y: 29.5, r: 1.65 },
      { id: 'p1_left_princess', team: 'red', role: 'princess', x: 3.5, y: 6.5, r: 1.25 },
      { id: 'p1_right_princess', team: 'red', role: 'princess', x: 14.5, y: 6.5, r: 1.25 },
      { id: 'p1_king', team: 'red', role: 'king', x: 9.0, y: 2.5, r: 1.65 },
    ]
    for (const d of defs) {
      const px = d.x * TILE_PX
      const py = d.y * TILE_PX
      const initFrame = d.role === 'king' ? `tower_king_${d.team}_sleeping` : `tower_princess_${d.team}_idle`
      const sprite = this.add.sprite(px, py - 4, 'royale', initFrame).setScale(d.role === 'king' ? 0.80 : 0.72).setDepth(24 + d.y * 0.2)

      const bw = d.role === 'king' ? 54 : 42
      const barY = d.team === 'red' ? py - 38 : py + 32
      const barBg = this.add.rectangle(px, barY, bw + 2, 7, 0x0b0e16, 0.92).setDepth(50)
      const barFill = this.add.rectangle(px - bw / 2, barY, bw, 5, d.team === 'blue' ? 0x40a5ff : 0xf25560, 1).setOrigin(0, 0.5).setDepth(51)
      const hpText = this.add
        .text(px, barY + (d.team === 'red' ? -10 : 10), '', {
          fontFamily: 'Consolas, monospace',
          fontSize: '10px',
          fontStyle: 'bold',
          color: '#eef2fa',
          stroke: '#0b0e16',
          strokeThickness: 2,
        })
        .setOrigin(0.5)
        .setDepth(51)

      this.towers.set(d.id, {
        ...d,
        px,
        py,
        bw,
        sprite,
        barBg,
        barFill,
        hpText,
        lastHp: d.role === 'king' ? 2400 : 1400,
        lastAlive: true,
      })
    }
  }

  setGameState(state) {
    this.latestState = state
  }

  setSelectedCard(card) {
    this.selectedCard = card
  }

  _syncTowers(towersData, delta) {
    if (!towersData) return
    this.smokeAccum += delta
    const emitSmoke = this.smokeAccum > 260
    if (emitSmoke) this.smokeAccum = 0

    for (const td of towersData) {
      const tw = this.towers.get(td.tower_id)
      if (!tw) continue
      const team = td.player_id === 0 ? 'blue' : 'red'
      const role = td.role === 'king' ? 'king' : 'princess'

      if (!td.alive) {
        if (tw.lastAlive) {
          tw.lastAlive = false
          this.fxPool.spawnExplosion(tw.px, tw.py, 78, true)
          this.fxPool.spawnDamageNumber(tw.px, tw.py - 12, tw.lastHp, '#ffaa33')
        }
        tw.sprite.setTexture('royale', `tower_${role}_${team}_ruined`)
        tw.barBg.setVisible(false)
        tw.barFill.setVisible(false)
        tw.hpText.setVisible(false)
        tw.lastHp = 0
        continue
      }

      tw.lastAlive = true
      tw.barBg.setVisible(true)
      tw.barFill.setVisible(true)
      tw.hpText.setVisible(true)
      tw.barFill.width = Math.max(0, tw.bw * td.hp_ratio)
      tw.hpText.setText(`${Math.ceil(td.hp)}`)

      let variant = 'idle'
      if (role === 'king' && !td.active) variant = 'sleeping'
      else if (td.hp_ratio < 0.55) variant = 'damaged'
      tw.sprite.setTexture('royale', `tower_${role}_${team}_${variant}`)

      if (td.hp < tw.lastHp - 0.5) {
        const dmg = tw.lastHp - td.hp
        tw.sprite.setTintFill(0xffffff)
        this.time.delayedCall(90, () => tw.sprite.clearTint())
        this.fxPool.spawnDamageNumber(tw.px, tw.py - 18, dmg, '#ff8e6b')
        this.fxPool.spawnHitSparks(tw.px, tw.py - 8, 0xffaa44, 5)
      }
      if (emitSmoke && td.hp_ratio < 0.55) {
        this.fxPool.spawnTowerSmoke(tw.px, tw.py)
      }
      tw.lastHp = td.hp
    }
  }

  _syncTroops(troopsData, delta) {
    const aliveIds = new Set()
    const lerpFactor = Math.min(1, (delta / 1000) * 16)

    for (const td of troopsData || []) {
      aliveIds.add(td.entity_id)
      const tx = td.x * TILE_PX
      const ty = td.y * TILE_PX
      const team = td.player_id === 0 ? 'blue' : 'red'
      let ent = this.troops.get(td.entity_id)

      if (!ent) {
        const baseScale = td.card_id === 'giant' ? 0.68 : td.card_id === 'skeleton_squad' ? 0.50 : 0.62
        const sprite = this.add.sprite(tx, ty, 'royale', `${td.card_id}_${team}_idle_0`).setScale(baseScale).setDepth(30 + td.y * 0.25)
        const bw = td.card_id === 'giant' ? 36 : 24
        const barBg = this.add.rectangle(tx, ty - 22, bw + 2, 5, 0x0b0e16, 0.9).setDepth(49)
        const barFill = this.add.rectangle(tx - bw / 2, ty - 22, bw, 3, td.player_id === 0 ? 0x40a5ff : 0xf25560, 1).setOrigin(0, 0.5).setDepth(50)
        ent = {
          id: td.entity_id,
          card_id: td.card_id,
          team,
          sprite,
          barBg,
          barFill,
          bw,
          targetX: tx,
          targetY: ty,
          lastHp: td.hp,
          dustTimer: 0,
          hitTimer: 0,
          dying: false,
        }
        this.troops.set(td.entity_id, ent)
        this.fxPool.spawnRing(tx, ty + 4, 22, td.player_id === 0 ? 0x40a5ff : 0xf25560, 220)
      }

      ent.targetX = tx
      ent.targetY = ty
      ent.sprite.x = Phaser.Math.Linear(ent.sprite.x, tx, lerpFactor)
      ent.sprite.y = Phaser.Math.Linear(ent.sprite.y, ty, lerpFactor)
      ent.sprite.setDepth(30 + (ent.sprite.y / TILE_PX) * 0.25)

      const barOffset = td.card_id === 'giant' ? 32 : 21
      ent.barBg.setPosition(ent.sprite.x, ent.sprite.y - barOffset)
      ent.barFill.setPosition(ent.sprite.x - ent.bw / 2, ent.sprite.y - barOffset)
      ent.barFill.width = Math.max(0, ent.bw * td.hp_ratio)

      // Flip sprite horizontally based on horizontal velocity
      if (Math.abs(td.vx) > 0.1) {
        ent.sprite.setFlipX(td.vx < 0)
      }

      // Hit reaction detection
      if (td.recently_hit || td.hp < ent.lastHp - 0.5) {
        const dmg = Math.max(1, ent.lastHp - td.hp)
        ent.hitTimer = 180
        this.fxPool.spawnHitSparks(ent.sprite.x, ent.sprite.y - 4, 0xffd25a, 5)
        if (dmg >= 15) this.fxPool.spawnDamageNumber(ent.sprite.x, ent.sprite.y - 14, dmg)
      }
      ent.lastHp = td.hp

      // Animation State Machine: hit -> attack -> walk -> idle
      let desiredAnim = `${td.card_id}_${team}_${td.anim_state || 'idle'}`
      if (ent.hitTimer > 0) {
        ent.hitTimer -= delta
        desiredAnim = `${td.card_id}_${team}_hit`
      }
      if (ent.sprite.anims.currentAnim?.key !== desiredAnim) {
        ent.sprite.play(desiredAnim, true)
      }

      // Footstep dust when walking
      if (td.anim_state === 'walk') {
        ent.dustTimer += delta
        if (ent.dustTimer > 280) {
          ent.dustTimer = 0
          this.fxPool.spawnDust(ent.sprite.x, ent.sprite.y + 12, 2)
        }
      }
    }

    // Trigger death animation & cleanup for eliminated troops
    for (const [eid, ent] of this.troops.entries()) {
      if (!aliveIds.has(eid) && !ent.dying) {
        ent.dying = true
        ent.barBg.destroy()
        ent.barFill.destroy()
        this.fxPool.spawnDust(ent.sprite.x, ent.sprite.y + 6, 6)
        const deathKey = `${ent.card_id}_${ent.team}_death`
        ent.sprite.play(deathKey, true)
        ent.sprite.once('animationcomplete', () => {
          ent.sprite.destroy()
          this.troops.delete(eid)
        })
        this.time.delayedCall(600, () => {
          if (this.troops.has(eid)) {
            ent.sprite.destroy()
            this.troops.delete(eid)
          }
        })
      }
    }
  }

  _syncProjectiles(projData) {
    const liveIds = new Set()
    for (const pr of projData || []) {
      liveIds.add(pr.proj_id)
      const kindKey = pr.kind === 'tower_bolt' ? (pr.player_id === 0 ? 'tower_bolt_blue' : 'tower_bolt_red') : pr.kind
      const item = this.projPool.acquire(pr.proj_id, kindKey)
      if (!item) continue

      const px = pr.x * TILE_PX
      const py = pr.y * TILE_PX
      const arcLift = pr.kind === 'fireball' ? Math.sin((pr.progress || 0) * Math.PI) * 44 : 0
      item.sprite.setPosition(px, py - arcLift)
      item.shadow.setPosition(px, py + 4)

      if (pr.kind !== 'fireball') {
        const angle = Math.atan2(pr.target_y * TILE_PX - py, pr.target_x * TILE_PX - px)
        item.sprite.setRotation(angle)
      } else {
        item.shadow.setScale(1.0 - 0.35 * Math.sin((pr.progress || 0) * Math.PI))
      }
      this.prevProjectiles.set(pr.proj_id, { x: px, y: py, kind: pr.kind })
    }

    for (const [pid, prev] of Array.from(this.prevProjectiles.entries())) {
      if (!liveIds.has(pid)) {
        this.projPool.release(pid)
        if (prev.kind === 'fireball') {
          this.fxPool.spawnExplosion(prev.x, prev.y, 2.5 * TILE_PX, true)
        } else {
          this.fxPool.spawnHitSparks(prev.x, prev.y, 0xffe484, 4)
        }
        this.prevProjectiles.delete(pid)
      }
    }
  }

  _syncEffects(effectsData) {
    const seen = new Set()
    for (const ef of effectsData || []) {
      const key = `${ef.kind}_${ef.x}_${ef.y}`
      seen.add(key)
      if (!this.prevEffectsKey.has(key)) {
        const px = ef.x * TILE_PX
        const py = ef.y * TILE_PX
        if (ef.kind === 'cleave') {
          this.fxPool.spawnRing(px, py, ef.radius * TILE_PX, 0xffaa44, 240)
          this.fxPool.spawnHitSparks(px, py, 0xffcf60, 8)
        } else if (ef.kind === 'spawn') {
          this.fxPool.spawnDust(px, py, 6)
        }
      }
    }
    this.prevEffectsKey = seen
  }

  _drawDeploymentPreview() {
    this.deployZoneGfx.clear()
    this.hoverGfx.clear()
    const st = this.latestState
    if (!st || !st.active || st.mode === 'ai_vs_ai' || !this.selectedCard || !this.hoverWorld) return

    const isSpell = this.selectedCard.card_type === 'spell'
    const affordable = (st.player?.elixir || 0) + 1e-6 >= this.selectedCard.cost

    // Highlight legal deployment territory for troop placement
    if (!isSpell) {
      this.deployZoneGfx.fillStyle(0x3ed686, 0.12)
      this.deployZoneGfx.fillRect(0, 17 * TILE_PX, SCENE_W, 15 * TILE_PX)
      const [lp, rp] = st.unlocked_pockets || [false, false]
      if (lp) this.deployZoneGfx.fillRect(0, 10.5 * TILE_PX, SCENE_W / 2, 4.5 * TILE_PX)
      if (rp) this.deployZoneGfx.fillRect(SCENE_W / 2, 10.5 * TILE_PX, SCENE_W / 2, 4.5 * TILE_PX)
    }

    const { x: wx, y: wy } = this.hoverWorld
    const [lp, rp] = st.unlocked_pockets || [false, false]
    let legal = isSpell || wy >= 17.15 || (wy >= 10.5 && wy <= 14.85 && ((lp && wx <= 9.0) || (rp && wx >= 9.0)))
    const color = legal && affordable ? 0x3ed686 : 0xf25560
    const radPx = (this.selectedCard.splash_radius > 0 ? this.selectedCard.splash_radius : 0.9) * TILE_PX
    this.hoverGfx.fillStyle(color, 0.22)
    this.hoverGfx.fillCircle(wx * TILE_PX, wy * TILE_PX, radPx)
    this.hoverGfx.lineStyle(2, color, 0.95)
    this.hoverGfx.strokeCircle(wx * TILE_PX, wy * TILE_PX, radPx)
  }

  update(time, delta) {
    // Continuous animated flowing river & torchlight flicker even when paused
    if (this.riverTile) {
      this.riverTile.tilePositionX += delta * 0.032
      this.riverShimmer.tilePositionX -= delta * 0.018
      this.riverShimmer.tilePositionY = Math.sin(time * 0.0025) * 3
    }
    for (let i = 0; i < (this.torches?.length || 0); i++) {
      const f = 0.18 + 0.08 * Math.sin(time * 0.011 + i * 1.7)
      this.torches[i].glow.setAlpha(f)
    }

    this.fpsAccum += delta
    if (this.fpsAccum > 400) {
      this.fpsAccum = 0
      if (this.onFps) this.onFps(Math.round(this.game.loop.actualFps))
    }

    if (this.latestState) {
      this._syncTowers(this.latestState.towers, delta)
      this._syncTroops(this.latestState.troops, delta)
      this._syncProjectiles(this.latestState.projectiles)
      this._syncEffects(this.latestState.effects)
    }
    this._drawDeploymentPreview()
  }
}
