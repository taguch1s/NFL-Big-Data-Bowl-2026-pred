# ...existing code...
import numpy as np
import pandas as pd

def compute_qb_pressure_features_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    フレーム単位 QBプレッシャー特徴量（Pythonループ排除版）
    必要列: game_id, play_id, frame_id, nfl_id, player_role, player_side,
            x, y, velocity_x, velocity_y
    生成列:
        qb_pocket_pressure, qb_time_to_pressure, qb_escape_angle_count,
        qb_pressure_direction_x, qb_pressure_direction_y,
        player_contributes_pressure, player_pressure_value
    """
    if df.empty:
        return pd.DataFrame(columns=[
            'game_id','play_id','frame_id','nfl_id',
            'qb_pocket_pressure','qb_time_to_pressure','qb_escape_angle_count',
            'qb_pressure_direction_x','qb_pressure_direction_y',
            'player_contributes_pressure','player_pressure_value'
        ])

    frame_keys = ['game_id','play_id','frame_id']
    player_keys = frame_keys + ['nfl_id']

    # QB (Passer) をフレーム単位で抽出（複数あれば最後を採用） → 1 row / frame
    qb = (
        df[df['player_role'] == 'Passer']
        .sort_values(player_keys)
        .groupby(frame_keys, as_index=False)
        .tail(1)
        .rename(columns={'x':'qb_x','y':'qb_y','velocity_x':'qb_vx','velocity_y':'qb_vy'})
        [[*frame_keys, 'qb_x','qb_y','qb_vx','qb_vy']]
    )

    # ディフェンダー抽出（nfl_id は1回だけ保持）
    defenders = (
        df[df['player_side'] == 'Defense'][player_keys + ['x','y','velocity_x','velocity_y']]
        .rename(columns={'x':'def_x','y':'def_y','velocity_x':'def_vx','velocity_y':'def_vy'})
    )

    # QB存在フレームとの内部結合 → 1 Defender × Frame
    # 注意: nfl_id では結合しない（フレーム単位で QB を全ディフェンダーに付与）
    pairs = defenders.merge(qb, on=frame_keys, how='inner')

    if pairs.empty:
        base = df[df['player_side'] == 'Defense'][player_keys].drop_duplicates()
        base['qb_pocket_pressure'] = 0.0
        base['qb_time_to_pressure'] = 10.0
        base['qb_escape_angle_count'] = 8
        base['qb_pressure_direction_x'] = 0.0
        base['qb_pressure_direction_y'] = 0.0
        base['player_contributes_pressure'] = 0
        base['player_pressure_value'] = 0.0
        return base

    # 距離・相対速度
    dx = pairs['def_x'].to_numpy() - pairs['qb_x'].to_numpy()
    dy = pairs['def_y'].to_numpy() - pairs['qb_y'].to_numpy()
    dist = np.sqrt(dx*dx + dy*dy)
    rel_vx = pairs['def_vx'].to_numpy() - pairs['qb_vx'].to_numpy()
    rel_vy = pairs['def_vy'].to_numpy() - pairs['qb_vy'].to_numpy()

    # 単位ベクトル
    unit_x = np.zeros_like(dx)
    unit_y = np.zeros_like(dy)
    valid = dist > 0.1
    unit_x[valid] = dx[valid] / dist[valid]
    unit_y[valid] = dy[valid] / dist[valid]

    # Closing speed: -(v_rel • u)
    closing = -(rel_vx * unit_x + rel_vy * unit_y)

    # 寄与マスク
    relevant = dist <= 15.0
    approaching = closing > 0
    contribute_mask = relevant & approaching

    # 寄与値
    contrib = np.zeros_like(closing)
    cm = contribute_mask
    contrib[cm] = np.exp(-dist[cm] / 5.0) * closing[cm]

    pairs['pressure_contribution'] = contrib
    pairs['closing_speed'] = closing
    pairs['dist_to_qb'] = dist
    pairs['contributes_flag'] = (contrib > 0).astype(np.int8)

    # フレーム集約（frame_keys 単位）
    def _time_to_pressure(sub_idx):
        sub = pairs.loc[sub_idx]
        mask = sub['contributes_flag'] == 1
        if not mask.any():
            return 10.0
        # dist / (closing + eps)
        return float(np.min(sub.loc[mask, 'dist_to_qb'] / (sub.loc[mask, 'closing_speed'] + 0.1)))

    # 重み付き方向合成
    w = pairs['pressure_contribution'].to_numpy()
    dir_x = np.zeros_like(w)
    dir_y = np.zeros_like(w)
    dir_x = w * unit_x
    dir_y = w * unit_y

    agg = pairs.groupby(frame_keys).apply(
        lambda g: pd.Series({
            'qb_pocket_pressure': g['pressure_contribution'].sum(),
            'qb_time_to_pressure': _time_to_pressure(g.index),
            'dir_x': dir_x[g.index].sum(),
            'dir_y': dir_y[g.index].sum(),
        })
    ).reset_index()

    # 正規化方向
    mag = np.sqrt(agg['dir_x']**2 + agg['dir_y']**2)
    agg['qb_pressure_direction_x'] = np.where(mag > 0, agg['dir_x']/mag, 0.0)
    agg['qb_pressure_direction_y'] = np.where(mag > 0, agg['dir_y']/mag, 0.0)
    agg = agg.drop(columns=['dir_x','dir_y'])

    # Escape angle count（8方向）
    close_mask = dist < 8.0
    close_df = pairs.loc[close_mask, frame_keys].copy()
    close_df['ux'] = unit_x[close_mask]
    close_df['uy'] = unit_y[close_mask]

    if close_df.empty:
        agg['qb_escape_angle_count'] = 8
    else:
        angles = np.arange(8) * np.pi/4
        esc_dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        def count_open(sub):
            vecs = sub[['ux','uy']].to_numpy()
            align = vecs @ esc_dirs.T
            blocked = (align > 0.5).any(axis=0)
            return int(8 - blocked.sum())

        escape_counts = close_df.groupby(frame_keys).apply(count_open).rename('qb_escape_angle_count').reset_index()
        agg = agg.merge(escape_counts, on=frame_keys, how='left')
        agg['qb_escape_angle_count'] = agg['qb_escape_angle_count'].fillna(8).astype(int)

    # プレイヤー別寄与
    contrib_player = pairs[player_keys + ['pressure_contribution','contributes_flag']].rename(columns={
        'pressure_contribution':'player_pressure_value',
        'contributes_flag':'player_contributes_pressure'
    })

    base_players = df[df['player_side']=='Defense'][player_keys].drop_duplicates()

    merged = base_players.merge(contrib_player, on=player_keys, how='inner', validate='one_to_one')

    # フレーム集約結果結合（frame_keys）
    out = merged.merge(agg, on=frame_keys, how='left')

    # 欠損補完
    out['qb_pocket_pressure'] = out['qb_pocket_pressure'].fillna(0.0)
    out['qb_time_to_pressure'] = out['qb_time_to_pressure'].fillna(10.0)
    out['qb_escape_angle_count'] = out['qb_escape_angle_count'].fillna(8).astype(int)
    out['qb_pressure_direction_x'] = out['qb_pressure_direction_x'].fillna(0.0)
    out['qb_pressure_direction_y'] = out['qb_pressure_direction_y'].fillna(0.0)
    out['player_pressure_value'] = out['player_pressure_value'].fillna(0.0)
    out['player_contributes_pressure'] = out['player_contributes_pressure'].fillna(0).astype(np.int8)

    return out[player_keys + [
        'qb_pocket_pressure','qb_time_to_pressure','qb_escape_angle_count',
        'qb_pressure_direction_x','qb_pressure_direction_y',
        'player_contributes_pressure','player_pressure_value'
    ]]
