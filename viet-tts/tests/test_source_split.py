from viettts.data import choose_splits, source_of


def test_episode_source_parser():
    assert source_of('/tmp/podcast_alpha_0008.wav') == 'podcast_alpha'
    assert source_of('/tmp/common_voice_vi_22.wav') == 'common_voice_vi'


def test_group_is_not_split_between_train_and_dev():
    records=[]
    for g in ('podA', 'podB', 'podC', 'podD', 'podE', 'podF', 'podG', 'podH', 'podI', 'podJ'):
        for n in range(25):
            records.append({'group':g, 'row':[f'{g}_{n}', f'{g} Câu có nội dung {n}', f'/tmp/{g}_{n}.wav']})
    subs, info=choose_splits(records, seed=42, dev_ratio=0.2)
    assert info['episode_overlap']==0
    assert info['grouped_episode_count']==10
    assert subs['train'] and subs['dev']
    assert not ({r[0].split('_')[0] for r in subs['train']} & {r[0].split('_')[0] for r in subs['dev']})


def test_small_single_group_falls_back_to_text_split():
    records=[{'group':'episode_1','row':[str(i), f'Tiếng Việt số {i}', '/tmp/x.wav']} for i in range(100)]
    subs, info=choose_splits(records, seed=42, dev_ratio=0.15)
    assert info['grouped_episode_count']==0
    assert subs['dev'] and subs['train']
