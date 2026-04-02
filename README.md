# playformer
A project building towards a transformer which predicts the next-play-type conditioned on previous plays in the drive. For BTE413

PlayFormer models offensive play-calling as a sequence prediction problem: given the history of plays in a drive and the current game state, it predicts whether the next call will be a pass, run, punt, or field goal. The key insight is that play calls are not independent: a team that just failed on two consecutive runs faces a different decision space than one riding back-to-back first downs. PlayFormer captures this with a causally-masked Transformer that attends over the full drive history.

Inspo / related background to read:
 - https://arashkhoeini.github.io/posts/FTTransformer/
