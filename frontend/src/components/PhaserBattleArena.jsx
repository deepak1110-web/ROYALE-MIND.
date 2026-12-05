import React, { useEffect, useRef } from 'react'
import Phaser from 'phaser'
import { BattleScene, SCENE_H, SCENE_W } from '../phaser/BattleScene.js'

export default function PhaserBattleArena({ battleState, selectedCard, onDeploy, onFps }) {
  const containerRef = useRef(null)
  const sceneRef = useRef(null)
  const gameRef = useRef(null)
  const callbacksRef = useRef({ onDeploy, onFps })

  callbacksRef.current = { onDeploy, onFps }

  useEffect(() => {
    if (!containerRef.current || gameRef.current) return

    const scene = new BattleScene()
    scene.onDeploy = (wx, wy) => callbacksRef.current.onDeploy?.(wx, wy)
    scene.onFps = (fps) => callbacksRef.current.onFps?.(fps)
    sceneRef.current = scene

    const game = new Phaser.Game({
      type: Phaser.AUTO,
      width: SCENE_W,
      height: SCENE_H,
      parent: containerRef.current,
      backgroundColor: '#0e131e',
      scale: {
        mode: Phaser.Scale.FIT,
        autoCenter: Phaser.Scale.CENTER_HORIZONTALLY,
      },
      fps: {
        target: 60,
        forceSetTimeOut: false,
      },
      render: {
        antialias: true,
        pixelArt: false,
      },
      scene: [scene],
    })
    gameRef.current = game

    return () => {
      game.destroy(true)
      gameRef.current = null
      sceneRef.current = null
    }
  }, [])

  useEffect(() => {
    if (sceneRef.current) {
      sceneRef.current.setGameState(battleState)
    }
  }, [battleState])

  useEffect(() => {
    if (sceneRef.current) {
      sceneRef.current.setSelectedCard(selectedCard)
    }
  }, [selectedCard])

  return (
    <div
      ref={containerRef}
      style={{
        width: '100%',
        maxWidth: 420,
        aspectRatio: `${SCENE_W} / ${SCENE_H}`,
        margin: '0 auto',
        borderRadius: 12,
        overflow: 'hidden',
        border: '2px solid var(--border)',
        boxShadow: '0 14px 36px rgba(0, 0, 0, 0.55)',
      }}
    />
  )
}
